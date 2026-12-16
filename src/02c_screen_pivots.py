# src/02c_screen_pivots.py
import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM


def to_input_ids(prefix_ids, device: str) -> torch.Tensor:
    if isinstance(prefix_ids, torch.Tensor):
        t = prefix_ids.detach().clone().to(device=device, dtype=torch.long)
    else:
        t = torch.tensor(prefix_ids, device=device, dtype=torch.long)
    return t.unsqueeze(0) if t.ndim == 1 else t


@torch.no_grad()
def collect_all_layers_last_token(
    model_name: str,
    device: str,
    dtype: torch.dtype,
    items: list[dict],
    desc: str,
) -> np.ndarray:
    """Runs parallel forward passes and returns last-token activations [N, num_layers, d_model] in float32."""
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
    num_layers = len(model.model.layers)
    d_model = model.config.hidden_size
    out_arr = np.empty((len(items), num_layers, d_model), dtype=np.float32)

    for i, item in enumerate(tqdm(items, desc=desc)):
        ids = to_input_ids(item["prefix_ids"], device)
        out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        # hidden_states[0] is embeddings; hidden_states[l + 1] is output of layer l (0..num_layers-1)
        for l_idx in range(num_layers):
            out_arr[i, l_idx] = out.hidden_states[l_idx + 1][0, -1].float().cpu().numpy()

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return out_arr


def score_layer(a_tr: np.ndarray, b_tr: np.ndarray, a_va: np.ndarray, b_va: np.ndarray) -> dict:
    """Computes drift magnitude, directional coherence, global-dir paired acc, and shrinkage Fisher LDA."""
    d_tr = b_tr - a_tr
    d_va = b_va - a_va

    norm_a = np.maximum(np.linalg.norm(a_va, axis=-1), 1e-12)
    norm_d = np.linalg.norm(d_va, axis=-1)
    rel_l2 = float(np.mean(norm_d / norm_a))
    abs_l2 = float(np.mean(norm_d))

    if abs_l2 < 1e-12:
        return {
            "abs_l2": 0.0,
            "rel_l2": 0.0,
            "coherence": 0.0,
            "global_paired": 0.5,
            "lda_paired": 0.5,
            "lda_unpaired": 0.5,
            "lda_auroc": 0.5,
        }

    # Directional coherence across unseen validation prompts
    mean_d_va = d_va.mean(axis=0)
    rms_d_va = float(np.sqrt(np.mean(np.sum(d_va ** 2, axis=-1))))
    coherence = float(np.linalg.norm(mean_d_va) / max(rms_d_va, 1e-12))

    # Global mean drift direction fit on train -> paired accuracy on val
    mu_tr = d_tr.mean(axis=0)
    mu_tr = mu_tr / max(float(np.linalg.norm(mu_tr)), 1e-12)
    global_paired = float(np.mean((d_va @ mu_tr) > 0.0))

    # Ledoit-Wolf shrinkage Fisher LDA (handles N < d_model cleanly)
    x_tr = np.vstack([a_tr, b_tr])
    y_tr = np.concatenate([np.zeros(len(a_tr), dtype=int), np.ones(len(b_tr), dtype=int)])
    x_va = np.vstack([a_va, b_va])
    y_va = np.concatenate([np.zeros(len(a_va), dtype=int), np.ones(len(b_va), dtype=int)])

    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(x_tr, y_tr)
    scores = lda.decision_function(x_va)

    n_va = len(a_va)
    lda_paired = float(np.mean(scores[n_va:] > scores[:n_va]))
    lda_unpaired = float(np.mean((scores > 0.0) == y_va))
    lda_auroc = float(roc_auc_score(y_va, scores))

    return {
        "abs_l2": abs_l2,
        "rel_l2": rel_l2,
        "coherence": coherence,
        "global_paired": global_paired,
        "lda_paired": lda_paired,
        "lda_unpaired": lda_unpaired,
        "lda_auroc": lda_auroc,
    }


def print_contrast_table(name: str, layer_metrics: dict[int, dict], key_layers: list[int]):
    print(f"\n=== {name} ===")
    print(f"{'Layer':<8} | {'Rel L2':>8} | {'Coher':>7} | {'GlobPair':>8} | {'LDAPair':>8} | {'LDAUnp':>8} | {'AUROC':>7}")
    print("-" * 70)
    for l_idx in key_layers:
        if l_idx in layer_metrics:
            m = layer_metrics[l_idx]
            print(
                f"L{l_idx:<7d} | {m['rel_l2']:8.4f} | {m['coherence']:7.4f} | "
                f"{m['global_paired']*100:7.1f}% | {m['lda_paired']*100:7.1f}% | "
                f"{m['lda_unpaired']*100:7.1f}% | {m['lda_auroc']:7.3f}"
            )
    best_l = max(layer_metrics, key=lambda l: (layer_metrics[l]["lda_auroc"], layer_metrics[l]["coherence"]))
    mb = layer_metrics[best_l]
    print("-" * 70)
    print(
        f"Best L{best_l:<2d} | {mb['rel_l2']:8.4f} | {mb['coherence']:7.4f} | "
        f"{mb['global_paired']*100:7.1f}% | {mb['lda_paired']*100:7.1f}% | "
        f"{mb['lda_unpaired']*100:7.1f}% | {mb['lda_auroc']:7.3f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--l-f", type=int, default=5)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--n-train", type=int, default=200)
    parser.add_argument("--n-val", type=int, default=100)
    args = parser.parse_args()

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()

    model_tag = args.model.split("/")[-1].lower()
    train_path = Path(f"cache/{model_tag}_bfloat16_lf{args.l_f}_k{args.k}_train.pt")
    val_path = Path(f"cache/{model_tag}_bfloat16_lf{args.l_f}_k{args.k}_val.pt")
    assert train_path.exists() and val_path.exists(), "Cached train/val files not found."

    train_items = torch.load(train_path, weights_only=False)["items"][: args.n_train]
    val_items = torch.load(val_path, weights_only=False)["items"][: args.n_val]
    all_items = train_items + val_items
    n_tr = len(train_items)
    print(f"Screening on {n_tr} train + {len(val_items)} val cached prefixes (parallel forward passes).")

    # 0. Baseline from existing cache (Layer l_f only): MPS bf16 GEMV vs GEMM
    base_dec_tr = np.stack([it["H_dec"][-1].float().numpy() for it in train_items])
    base_pre_tr = np.stack([it["H_pre"][-1].float().numpy() for it in train_items])
    base_dec_va = np.stack([it["H_dec"][-1].float().numpy() for it in val_items])
    base_pre_va = np.stack([it["H_pre"][-1].float().numpy() for it in val_items])
    baseline_l5 = {args.l_f: score_layer(base_dec_tr, base_pre_tr, base_dec_va, base_pre_va)}

    # 1. Collect last-token activations across all layers for each backend/dtype
    mps_bf16 = collect_all_layers_last_token(args.model, "mps", torch.bfloat16, all_items, "MPS bfloat16")
    cpu_bf16 = collect_all_layers_last_token(args.model, "cpu", torch.bfloat16, all_items, "CPU bfloat16")
    mps_fp16 = collect_all_layers_last_token(args.model, "mps", torch.float16, all_items, "MPS float16 ")

    # Screen raw residual layers 0..22 (layer 23 in HF hidden_states includes final RMSNorm)
    num_raw_layers = mps_bf16.shape[1] - 1
    key_layers = [args.l_f, 11, 15, num_raw_layers - 1]

    contrasts = {
        "mps_bf16_vs_cpu_bf16": ("PIVOT 1: MPS bfloat16 vs CPU bfloat16 (Cross-Backend)", mps_bf16, cpu_bf16),
        "mps_bf16_vs_mps_fp16": ("PIVOT 2: MPS bfloat16 vs MPS float16 (Precision Control)", mps_bf16, mps_fp16),
    }

    print_contrast_table(
        f"BASELINE (Cached L{args.l_f}): MPS bfloat16 GEMV vs GEMM (Same-Chip)",
        baseline_l5,
        [args.l_f],
    )

    results = {
        "args": vars(args),
        "baseline_gemv_vs_gemm_lf": baseline_l5[args.l_f],
        "contrasts": {},
    }

    for key, (label, arr_a, arr_b) in contrasts.items():
        layer_metrics = {}
        for l_idx in range(num_raw_layers):
            layer_metrics[l_idx] = score_layer(
                arr_a[:n_tr, l_idx],
                arr_b[:n_tr, l_idx],
                arr_a[n_tr:, l_idx],
                arr_b[n_tr:, l_idx],
            )
        print_contrast_table(label, layer_metrics, key_layers)
        results["contrasts"][key] = {str(k): v for k, v in layer_metrics.items()}

    out_path = Path(f"results/pivot_screen_{model_tag}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved screening results to {out_path}")


if __name__ == "__main__":
    main()