# src/02b_diagnose_signal.py
import argparse
import inspect
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM, DynamicCache


def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_cache_kwarg_name(model) -> str:
    params = inspect.signature(model.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


class SequenceRecorder:
    """Captures residual vectors across a slice of tokens for every layer in lossless model dtype."""

    def __init__(self, model):
        self.layers = model.model.layers
        self.num_layers = len(self.layers)
        self.handles = []
        self.buffers = [None] * self.num_layers
        self.start_idx = -1
        self.active = False

    def _make_hook(self, layer_idx: int):
        def hook_fn(_module, _inp, out):
            if not self.active:
                return
            hidden = out[0] if isinstance(out, tuple) else out
            # Save slice [start_idx:] for batch 0 -> shape [num_toks, d_model]
            sl = hidden[0, self.start_idx :, :]
            self.buffers[layer_idx] = sl.detach().to("cpu")

        return hook_fn

    def register(self):
        for idx, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_hook(self._make_hook(idx)))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def capture_next(self, start_idx: int = -1):
        self.buffers = [None] * self.num_layers
        self.start_idx = start_idx
        self.active = True

    def stop_and_read(self) -> torch.Tensor:
        self.active = False
        return torch.stack(self.buffers, dim=0)  # [num_layers, num_toks, d_model]


@torch.no_grad()
def collect_all_decode_and_prefill_tokens(model, recorder, prompt_ids: list[int], k: int, cache_kwarg: str):
    """
    Runs Mode A (k steps) and Mode B (parallel prefill) on MPS.
    Returns H_dec and H_pre of shape [num_layers, k-1, d_model] covering tokens y_1 .. y_{k-1}.
    """
    P = len(prompt_ids)
    cache = DynamicCache(config=model.config)

    # Step 0: Prefill prompt
    inp = torch.tensor([prompt_ids], device="mps", dtype=torch.long)
    pos_ids = torch.arange(0, P, device="mps", dtype=torch.long).unsqueeze(0)
    cache_pos = torch.arange(0, P, device="mps", dtype=torch.long)
    attn_mask = torch.ones((1, P), device="mps", dtype=torch.long)

    out = model(
        input_ids=inp,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        cache_position=cache_pos,
        use_cache=True,
        **{cache_kwarg: cache},
    )
    next_tok = int(out.logits[0, -1].argmax().item())
    generated = [next_tok]
    dec_steps = []

    # Steps t = 1 .. k-1: record EVERY decode token y_1 .. y_{k-1}
    for t in range(1, k):
        cur_pos = P + t - 1
        tok_in = torch.tensor([[next_tok]], device="mps", dtype=torch.long)
        pos_ids = torch.tensor([[cur_pos]], device="mps", dtype=torch.long)
        cache_pos = torch.tensor([cur_pos], device="mps", dtype=torch.long)
        attn_mask = torch.ones((1, P + t), device="mps", dtype=torch.long)

        recorder.capture_next(start_idx=0)  # only 1 token in input -> [num_layers, 1, d_model]
        out = model(
            input_ids=tok_in,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            use_cache=True,
            **{cache_kwarg: cache},
        )
        dec_steps.append(recorder.stop_and_read())  # [num_layers, 1, d_model]

        next_tok = int(out.logits[0, -1].argmax().item())
        if t < k - 1:
            generated.append(next_tok)

    H_dec = torch.cat(dec_steps, dim=1)  # [num_layers, k-1, d_model]

    # Mode B: Single parallel pass on [prompt, y_1, ..., y_{k-1}]
    full_ids = prompt_ids + generated
    L = len(full_ids)
    cache_b = DynamicCache(config=model.config)
    inp_b = torch.tensor([full_ids], device="mps", dtype=torch.long)
    pos_b = torch.arange(0, L, device="mps", dtype=torch.long).unsqueeze(0)
    cpos_b = torch.arange(0, L, device="mps", dtype=torch.long)
    mask_b = torch.ones((1, L), device="mps", dtype=torch.long)

    recorder.capture_next(start_idx=P)  # tokens y_1 .. y_{k-1} sit at indices P .. P+k-2
    model(
        input_ids=inp_b,
        attention_mask=mask_b,
        position_ids=pos_b,
        cache_position=cpos_b,
        use_cache=True,
        **{cache_kwarg: cache_b},
    )
    H_pre = recorder.stop_and_read()  # [num_layers, k-1, d_model]
    assert H_dec.shape == H_pre.shape, f"Shape mismatch: {H_dec.shape} vs {H_pre.shape}"
    return H_dec, H_pre


def regularized_lda_sweep(A_tr: np.ndarray, B_tr: np.ndarray, A_va: np.ndarray, B_va: np.ndarray, A_va_last: np.ndarray, B_va_last: np.ndarray):
    """
    Closed-form regularized Fisher LDA: w = (Sigma_within + reg * I)^(-1) * (mean_B - mean_A).
    Divides out prompt-to-prompt semantic variance to find low-noise signal directions.
    """
    mu_a = A_tr.mean(axis=0)
    mu_b = B_tr.mean(axis=0)
    delta_mu = mu_b - mu_a
    mid = 0.5 * (mu_a + mu_b)

    # Pooled within-class covariance (shape [d, d])
    Ac = A_tr - mu_a
    Bc = B_tr - mu_b
    n_total = len(A_tr) + len(B_tr)
    sigma = (Ac.T @ Ac + Bc.T @ Bc) / n_total
    diag_mean = float(np.trace(sigma) / sigma.shape[0])

    best_val_all = 0.0
    best_val_last = 0.0
    best_reg = 0.0

    for alpha in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
        reg_sigma = sigma + (alpha * diag_mean) * np.eye(sigma.shape[0], dtype=np.float64)
        w = np.linalg.solve(reg_sigma, delta_mu)

        # Unpaired accuracy on all val tokens
        acc_a = ((A_va - mid) @ w < 0).mean()
        acc_b = ((B_va - mid) @ w > 0).mean()
        val_all = 0.5 * (acc_a + acc_b)

        # Unpaired accuracy on last token only (exact apples-to-apples with 02_measure_signal.py)
        acc_a_l = ((A_va_last - mid) @ w < 0).mean()
        acc_b_l = ((B_va_last - mid) @ w > 0).mean()
        val_last = 0.5 * (acc_a_l + acc_b_l)

        if val_all > best_val_all:
            best_val_all = float(val_all)
            best_val_last = float(val_last)
            best_reg = alpha

    return best_val_all, best_val_last, best_reg


def quick_mlp_probe(A_tr: np.ndarray, B_tr: np.ndarray, A_va: np.ndarray, B_va: np.ndarray) -> float:
    """Small 2-layer nonlinear MLP trained on MPS to test for nonlinearly separable signal."""
    torch.manual_seed(42)
    X_tr = np.concatenate([A_tr, B_tr], axis=0).astype(np.float32)
    y_tr = np.concatenate([np.zeros(len(A_tr)), np.ones(len(B_tr))]).astype(np.float32)
    X_va = np.concatenate([A_va, B_va], axis=0).astype(np.float32)
    y_va = np.concatenate([np.zeros(len(A_va)), np.ones(len(B_va))]).astype(np.float32)

    # Standardize using train stats only
    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr_t = torch.tensor((X_tr - mean) / std, device="mps")
    y_tr_t = torch.tensor(y_tr, device="mps").unsqueeze(1)
    X_va_t = torch.tensor((X_va - mean) / std, device="mps")
    y_va_t = torch.tensor(y_va, device="mps").unsqueeze(1)

    d = X_tr.shape[1]
    net = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1)).to("mps")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    bs = 256
    n = len(X_tr_t)
    for _ in range(15):
        perm = torch.randperm(n, device="mps")
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = loss_fn(net(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()

    with torch.no_grad():
        preds = (net(X_va_t) > 0).float()
        acc = float((preds == y_va_t).float().mean().item())
    torch.mps.empty_cache()
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--n-train", type=int, default=150)
    parser.add_argument("--n-val", type=int, default=50)
    args = parser.parse_args()

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    set_all_seeds(42)

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    splits = json.loads(Path("data/splits.json").read_text())["splits"]
    train_prompts = splits["train"][: args.n_train]
    val_prompts = splits["val"][: args.n_val]
    all_prompts = train_prompts + val_prompts

    print(f"Loading {args.model} ({args.dtype}) on MPS...")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to("mps").eval()
    cache_kwarg = get_cache_kwarg_name(model)
    num_layers = len(model.model.layers)

    recorder = SequenceRecorder(model)
    recorder.register()

    dec_list, pre_list = [], []
    for rec in tqdm(all_prompts, desc=f"Collecting all {args.k - 1} decode tokens/prompt"):
        h_dec, h_pre = collect_all_decode_and_prefill_tokens(model, recorder, rec["input_ids"], args.k, cache_kwarg)
        dec_list.append(h_dec)
        pre_list.append(h_pre)

    recorder.remove()
    del model
    torch.mps.empty_cache()

    # Shapes: [N_prompts, num_layers, k-1, d_model]
    H_dec = torch.stack(dec_list, dim=0)
    H_pre = torch.stack(pre_list, dim=0)
    n_tr = args.n_train

    print(f"\nCollected {n_tr * (args.k - 1)} train pairs and {args.n_val * (args.k - 1)} val pairs per layer.")
    print(
        f"\n{'Layer':>5} | {'Coherence':>9} | {'Paired Val':>10} | {'LDA Val(All)':>12} | {'LDA Val(Last)':>13} | {'MLP Val':>8}"
    )
    print("-" * 72)

    results = []
    mlp_layers = {0, 4, 8, 12, 16, 20, num_layers - 1}

    for l in range(num_layers):
        A_tr = H_dec[:n_tr, l].float().numpy().reshape(-1, H_dec.shape[-1]).astype(np.float64)
        B_tr = H_pre[:n_tr, l].float().numpy().reshape(-1, H_pre.shape[-1]).astype(np.float64)
        A_va = H_dec[n_tr:, l].float().numpy().reshape(-1, H_dec.shape[-1]).astype(np.float64)
        B_va = H_pre[n_tr:, l].float().numpy().reshape(-1, H_pre.shape[-1]).astype(np.float64)
        A_va_last = H_dec[n_tr:, l, -1, :].float().numpy().astype(np.float64)
        B_va_last = H_pre[n_tr:, l, -1, :].float().numpy().astype(np.float64)

        # 1. Paired directionality test
        diff_tr = B_tr - A_tr
        diff_va = B_va - A_va
        mean_diff = diff_tr.mean(axis=0)
        mean_norm = float(np.linalg.norm(mean_diff))
        rms_norm = float(np.sqrt(np.mean(np.sum(diff_tr**2, axis=1))))
        coherence = mean_norm / max(rms_norm, 1e-12)

        mu_hat = mean_diff / max(mean_norm, 1e-12)
        paired_val_acc = float(((diff_va @ mu_hat) > 0).mean())

        # 2. Regularized Fisher LDA (unpaired, N >> d)
        lda_all, lda_last, best_reg = regularized_lda_sweep(A_tr, B_tr, A_va, B_va, A_va_last, B_va_last)

        # 3. Quick nonlinear MLP on selected layers
        mlp_acc = quick_mlp_probe(A_tr, B_tr, A_va, B_va) if l in mlp_layers else None
        mlp_str = f"{mlp_acc*100:6.1f}%" if mlp_acc is not None else "    -- "

        print(
            f"{l:5d} | {coherence:9.4f} | {paired_val_acc*100:9.1f}% "
            f"| {lda_all*100:11.1f}% | {lda_last*100:12.1f}% | {mlp_str}"
        )
        results.append(
            {
                "layer": l,
                "coherence": coherence,
                "paired_val_acc": paired_val_acc,
                "lda_val_all": lda_all,
                "lda_val_last": lda_last,
                "best_lda_reg": best_reg,
                "mlp_val_all": mlp_acc,
            }
        )

    out_path = Path(f"results/phase1_diag_{args.dtype}_k{args.k}.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved diagnostic table to {out_path}")


if __name__ == "__main__":
    main()