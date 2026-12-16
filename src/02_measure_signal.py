import argparse
import inspect
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_cache_kwarg_name(model) -> str:
    """transformers 5.24+ renamed past_key_values to cache; detect exact parameter name."""
    params = inspect.signature(model.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


class ResidualRecorder:
    """
    Attaches one forward hook to every transformer block in model.model.layers.
    Saves the residual-stream vector at a target token index (default: -1) on CPU in float32.
    """

    def __init__(self, model):
        self.layers = model.model.layers
        self.num_layers = len(self.layers)
        self.handles = []
        self.buffers = [None] * self.num_layers
        self.target_batch_idx = 0
        self.target_token_idx = -1
        self.active = False

    def _make_hook(self, layer_idx: int):
        def hook_fn(_module, _inp, out):
            if not self.active:
                return
            hidden = out[0] if isinstance(out, tuple) else out
            vec = hidden[self.target_batch_idx, self.target_token_idx, :]
            self.buffers[layer_idx] = vec.detach().to("cpu", dtype=torch.float32)

        return hook_fn

    def register(self):
        for idx, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_hook(self._make_hook(idx)))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def capture_next(self, batch_idx: int = 0, token_idx: int = -1):
        self.buffers = [None] * self.num_layers
        self.target_batch_idx = batch_idx
        self.target_token_idx = token_idx
        self.active = True

    def stop_and_read(self) -> torch.Tensor:
        self.active = False
        assert all(b is not None for b in self.buffers), "One or more layer hooks did not fire!"
        return torch.stack(self.buffers, dim=0)  # shape: [num_layers, d_model]


@torch.no_grad()
def run_mode_a_decode(
    model,
    recorder: ResidualRecorder,
    prompt_ids: list[int],
    k: int,
    device: str,
    cache_kwarg: str,
) -> tuple[list[int], torch.Tensor, int, torch.Tensor]:
    """
    Mode A: Genuine autoregressive KV-cache decode for k steps (greedy argmax).
    Returns:
      - full_ids:       [prompt, y_1, ..., y_{k-1}] (length P + k - 1)
      - h_decode:       residual vectors at token y_{k-1}, shape [num_layers, d_model]
      - y_k_decode:     predicted next token ID y_k
      - h_prompt_last:  residual vectors at prompt[-1] from Step 0 (for Prefix Match Control)
    """
    P = len(prompt_ids)
    cache = DynamicCache(config=model.config)

    # Step 0: Prefill prompt of length P
    inp = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    pos_ids = torch.arange(0, P, device=device, dtype=torch.long).unsqueeze(0)
    cache_pos = torch.arange(0, P, device=device, dtype=torch.long)
    attn_mask = torch.ones((1, P), device=device, dtype=torch.long)

    recorder.capture_next(batch_idx=0, token_idx=-1)
    out = model(
        input_ids=inp,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        cache_position=cache_pos,
        use_cache=True,
        **{cache_kwarg: cache},
    )
    h_prompt_last = recorder.stop_and_read()
    next_tok = int(out.logits[0, -1].argmax().item())

    generated = [next_tok]  # starts with [y_1]
    h_decode = None

    # Steps t = 1 .. k-1: Feed single token y_t using KV cache (GEMV path)
    for t in range(1, k):
        cur_pos = P + t - 1
        tok_in = torch.tensor([[next_tok]], device=device, dtype=torch.long)
        pos_ids = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
        cache_pos = torch.tensor([cur_pos], device=device, dtype=torch.long)
        attn_mask = torch.ones((1, P + t), device=device, dtype=torch.long)

        if t == k - 1:
            recorder.capture_next(batch_idx=0, token_idx=-1)

        out = model(
            input_ids=tok_in,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            use_cache=True,
            **{cache_kwarg: cache},
        )

        if t == k - 1:
            h_decode = recorder.stop_and_read()

        next_tok = int(out.logits[0, -1].argmax().item())
        if t < k - 1:
            generated.append(next_tok)  # keeps [y_1, ..., y_{k-1}]

    y_k_decode = next_tok
    full_ids = prompt_ids + generated
    assert len(full_ids) == P + k - 1
    return full_ids, h_decode, y_k_decode, h_prompt_last


@torch.no_grad()
def run_mode_b_prefill(
    model,
    recorder: ResidualRecorder,
    seq_ids: list[int],
    device: str,
    cache_kwarg: str,
) -> tuple[torch.Tensor, int]:
    """
    Mode B: Single parallel forward pass over seq_ids (GEMM path).
    Returns residual vectors at index -1 [num_layers, d_model] and predicted next token ID.
    """
    L = len(seq_ids)
    cache = DynamicCache(config=model.config)
    inp = torch.tensor([seq_ids], device=device, dtype=torch.long)
    pos_ids = torch.arange(0, L, device=device, dtype=torch.long).unsqueeze(0)
    cache_pos = torch.arange(0, L, device=device, dtype=torch.long)
    attn_mask = torch.ones((1, L), device=device, dtype=torch.long)

    recorder.capture_next(batch_idx=0, token_idx=-1)
    out = model(
        input_ids=inp,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        cache_position=cache_pos,
        use_cache=True,
        **{cache_kwarg: cache},
    )
    h_prefill = recorder.stop_and_read()
    y_next = int(out.logits[0, -1].argmax().item())
    return h_prefill, y_next


@torch.no_grad()
def run_batched_prefill_slot0(
    model,
    recorder: ResidualRecorder,
    target_ids: list[int],
    cotenant_ids_list: list[list[int]],
    pad_token_id: int,
    device: str,
    cache_kwarg: str,
) -> tuple[torch.Tensor, int]:
    """
    Batch-invariance probe: place target_ids in batch slot 0 with 7 co-tenants (bs=8).
    Uses RIGHT-padding so target_ids tokens occupy exact positions 0..L0-1 with no pad before them.
    """
    batch_seqs = [target_ids] + cotenant_ids_list
    bs = len(batch_seqs)
    L0 = len(target_ids)
    max_len = max(len(s) for s in batch_seqs)

    inp = torch.full((bs, max_len), pad_token_id, device=device, dtype=torch.long)
    attn_mask = torch.zeros((bs, max_len), device=device, dtype=torch.long)
    pos_ids = torch.zeros((bs, max_len), device=device, dtype=torch.long)

    for b, seq in enumerate(batch_seqs):
        n = len(seq)
        inp[b, :n] = torch.tensor(seq, device=device, dtype=torch.long)
        attn_mask[b, :n] = 1
        pos_ids[b, :n] = torch.arange(0, n, device=device, dtype=torch.long)

    cache = DynamicCache(config=model.config)
    cache_pos = torch.arange(0, max_len, device=device, dtype=torch.long)

    recorder.capture_next(batch_idx=0, token_idx=L0 - 1)
    out = model(
        input_ids=inp,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        cache_position=cache_pos,
        use_cache=True,
        **{cache_kwarg: cache},
    )
    h_bs8 = recorder.stop_and_read()
    y_next = int(out.logits[0, L0 - 1].argmax().item())
    return h_bs8, y_next


def evaluate_pair(
    name: str,
    H_a_train: np.ndarray,
    H_b_train: np.ndarray,
    H_a_val: np.ndarray,
    H_b_val: np.ndarray,
    y_agree_val: float,
) -> dict:
    """
    Compute per-layer L2 drift and held-out L2-regularized linear probe accuracy.
    Inputs have shape [N, num_layers, d_model].
    """
    num_layers = H_a_train.shape[1]
    n_tr = H_a_train.shape[0]
    n_va = H_a_val.shape[0]

    y_tr = np.concatenate([np.zeros(n_tr, dtype=int), np.ones(n_tr, dtype=int)])
    y_va = np.concatenate([np.zeros(n_va, dtype=int), np.ones(n_va, dtype=int)])

    per_layer = []
    for l in range(num_layers):
        diff_val = H_b_val[:, l, :] - H_a_val[:, l, :]
        abs_l2 = np.linalg.norm(diff_val, axis=1)
        ref_l2 = np.linalg.norm(H_a_val[:, l, :], axis=1)
        rel_l2 = abs_l2 / np.maximum(ref_l2, 1e-12)

        X_tr = np.concatenate([H_a_train[:, l, :], H_b_train[:, l, :]], axis=0)
        X_va = np.concatenate([H_a_val[:, l, :], H_b_val[:, l, :]], axis=0)

        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        )
        clf.fit(X_tr, y_tr)
        train_acc = float(clf.score(X_tr, y_tr))
        val_acc = float(clf.score(X_va, y_va))

        per_layer.append(
            {
                "layer": l,
                "mean_abs_l2": float(abs_l2.mean()),
                "mean_rel_l2": float(rel_l2.mean()),
                "probe_train_acc": train_acc,
                "probe_val_acc": val_acc,
            }
        )

    best = max(per_layer, key=lambda r: r["probe_val_acc"])
    return {
        "pair_name": name,
        "val_top1_agreement": float(y_agree_val),
        "best_layer": best["layer"],
        "best_val_probe_acc": best["probe_val_acc"],
        "per_layer": per_layer,
    }


def print_pair_table(summary: dict):
    print(f"\n=== PAIR: {summary['pair_name']} ===")
    print(
        f"Val Top-1 Agreement: {summary['val_top1_agreement']*100:.1f}% | "
        f"Peak Val Probe Acc: {summary['best_val_probe_acc']*100:.1f}% at Layer {summary['best_layer']}"
    )
    print(f"{'Layer':>5} | {'Abs L2':>10} | {'Rel L2':>10} | {'Train Acc':>9} | {'Val Acc':>7}")
    print("-" * 55)
    for r in summary["per_layer"]:
        print(
            f"{r['layer']:5d} | {r['mean_abs_l2']:10.3e} | {r['mean_rel_l2']:10.3e} "
            f"| {r['probe_train_acc']*100:8.1f}% | {r['probe_val_acc']*100:6.1f}%"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--n-train", type=int, default=150)
    parser.add_argument("--n-val", type=int, default=50)
    args = parser.parse_args()

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0", (
        "Run with PYTORCH_ENABLE_MPS_FALLBACK=0 to prevent silent CPU fallbacks."
    )
    assert torch.backends.mps.is_available(), "MPS backend is required."
    set_all_seeds(42)

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    splits = json.loads(Path("data/splits.json").read_text())["splits"]
    train_prompts = splits["train"][: args.n_train]
    val_prompts = splits["val"][: args.n_val]
    all_prompts = train_prompts + val_prompts
    n_total = len(all_prompts)

    print(f"Loading {args.model} in {args.dtype} on MPS...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to("mps").eval()
    cache_kwarg = get_cache_kwarg_name(model)
    print(f"Detected cache kwarg: '{cache_kwarg}' | Layers: {len(model.model.layers)}")

    recorder = ResidualRecorder(model)
    recorder.register()

    # ------------------------------------------------------------------
    # MANDATORY SANITY CHECKS (Prompt 0)
    # ------------------------------------------------------------------
    p0 = all_prompts[0]["input_ids"]
    seq0, _, _, h_step0 = run_mode_a_decode(model, recorder, p0, args.k, "mps", cache_kwarg)
    h_pre0_1, _ = run_mode_b_prefill(model, recorder, seq0, "mps", cache_kwarg)
    h_pre0_2, _ = run_mode_b_prefill(model, recorder, seq0, "mps", cache_kwarg)
    h_prompt_standalone, _ = run_mode_b_prefill(model, recorder, p0, "mps", cache_kwarg)

    null_max = (h_pre0_1 - h_pre0_2).abs().max().item()
    prefix_max = (h_step0 - h_prompt_standalone).abs().max().item()
    print("\n=== MANDATORY SANITY CHECKS ===")
    print(f"Null Control (Mode B vs Mode B):         max_abs = {null_max:.3e} (must be 0.0)")
    print(f"Prefix Match Control (Step 0 vs Prompt): max_abs = {prefix_max:.3e} (must be 0.0)")
    assert null_max == 0.0, f"Null Control FAILED: {null_max}"
    assert prefix_max == 0.0, f"Prefix Match Control FAILED: {prefix_max}"
    print("Both sanity checks PASSED (exact 0.0 across all layers).\n")

    # ------------------------------------------------------------------
    # 1. PRIMARY TARGET: MODE A (DECODE) vs MODE B (PREFILL) ON MPS
    # ------------------------------------------------------------------
    full_seqs = []
    H_decode_list, H_prefill_list = [], []
    y_dec_list, y_pre_list = [], []

    for rec in tqdm(all_prompts, desc=f"MPS Mode A vs Mode B (k={args.k})"):
        seq_ids, h_dec, y_dec, _ = run_mode_a_decode(
            model, recorder, rec["input_ids"], args.k, "mps", cache_kwarg
        )
        h_pre, y_pre = run_mode_b_prefill(model, recorder, seq_ids, "mps", cache_kwarg)
        full_seqs.append(seq_ids)
        H_decode_list.append(h_dec.numpy())
        H_prefill_list.append(h_pre.numpy())
        y_dec_list.append(y_dec)
        y_pre_list.append(y_pre)

    torch.mps.empty_cache()

    # ------------------------------------------------------------------
    # 2. BATCH-INVARIANCE PAIR: bs=1 vs bs=8 ON MPS
    # ------------------------------------------------------------------
    H_bs8_list, y_bs8_list = [], []
    for i in tqdm(range(n_total), desc="MPS Batch Size 1 vs 8"):
        # Pick 7 co-tenants strictly from the SAME split (zero train/val cross-talk)
        if i < args.n_train:
            pool = [j for j in range(args.n_train) if j != i]
        else:
            pool = [j for j in range(args.n_train, n_total) if j != i]
        cotenants = [full_seqs[j] for j in pool[:7]]
        h_bs8, y_bs8 = run_batched_prefill_slot0(
            model, recorder, full_seqs[i], cotenants, pad_id, "mps", cache_kwarg
        )
        H_bs8_list.append(h_bs8.numpy())
        y_bs8_list.append(y_bs8)

    torch.mps.empty_cache()

    # ------------------------------------------------------------------
    # 3. CALIBRATION PAIR: MPS vs CPU (reuse same model weights in RAM)
    # ------------------------------------------------------------------
    print("\nMoving model to CPU for Calibration Pair (MPS vs CPU)...")
    model = model.to("cpu").eval()
    torch.mps.empty_cache()

    H_cpu_list, y_cpu_list = [], []
    for seq_ids in tqdm(full_seqs, desc="CPU Prefill Calibration"):
        h_cpu, y_cpu = run_mode_b_prefill(model, recorder, seq_ids, "cpu", cache_kwarg)
        H_cpu_list.append(h_cpu.numpy())
        y_cpu_list.append(y_cpu)

    recorder.remove()

    # Stack into [N, num_layers, d_model]
    H_dec = np.stack(H_decode_list, axis=0)
    H_pre = np.stack(H_prefill_list, axis=0)
    H_bs8 = np.stack(H_bs8_list, axis=0)
    H_cpu = np.stack(H_cpu_list, axis=0)

    n_tr = args.n_train
    agree_ab = float(np.mean([a == b for a, b in zip(y_dec_list[n_tr:], y_pre_list[n_tr:])]))
    agree_bs = float(np.mean([a == b for a, b in zip(y_pre_list[n_tr:], y_bs8_list[n_tr:])]))
    agree_cpu = float(np.mean([a == b for a, b in zip(y_pre_list[n_tr:], y_cpu_list[n_tr:])]))

    res_cpu = evaluate_pair(
        "Calibration: MPS vs CPU", H_pre[:n_tr], H_cpu[:n_tr], H_pre[n_tr:], H_cpu[n_tr:], agree_cpu
    )
    res_bs = evaluate_pair(
        "Batch Invariance: bs=1 vs bs=8 (MPS)", H_pre[:n_tr], H_bs8[:n_tr], H_pre[n_tr:], H_bs8[n_tr:], agree_bs
    )
    res_ab = evaluate_pair(
        f"Primary: Mode A Decode vs Mode B Prefill (MPS, k={args.k})",
        H_dec[:n_tr],
        H_pre[:n_tr],
        H_dec[n_tr:],
        H_pre[n_tr:],
        agree_ab,
    )

    for res in (res_cpu, res_bs, res_ab):
        print_pair_table(res)

    model_tag = args.model.split("/")[-1].lower()
    out_path = Path(f"results/phase1_{model_tag}_{args.dtype}_k{args.k}.json")
    payload = {
        "model": args.model,
        "dtype": args.dtype,
        "k": args.k,
        "n_train": args.n_train,
        "n_val": args.n_val,
        "sanity_checks": {"null_control_max_abs": null_max, "prefix_match_max_abs": prefix_max},
        "pairs": {"mps_vs_cpu": res_cpu, "bs1_vs_bs8": res_bs, "decode_vs_prefill": res_ab},
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Phase 1 results to {out_path}")

    peak = res_ab["best_val_probe_acc"]
    print("\n=== GO / NO-GO GATE ===")
    if peak > 0.70:
        print(f"PASS: Primary target hit {peak*100:.1f}% val probe acc at Layer {res_ab['best_layer']}.")
    else:
        print(f"HOLD: Primary target is {peak*100:.1f}% at k={args.k}. Try --k 64, --k 128, or --dtype float16.")


if __name__ == "__main__":
    main()