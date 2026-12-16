# src/04c_structure_and_overfit.py
import os
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM


def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_layer_slice(base_qwen, hidden_states: torch.Tensor, start_layer: int, end_layer_exclusive: int) -> torch.Tensor:
    seq_len = hidden_states.shape[1]
    device = hidden_states.device
    position_ids = torch.arange(0, seq_len, device=device, dtype=torch.long).unsqueeze(0)
    cache_position = torch.arange(0, seq_len, device=device, dtype=torch.long)
    position_embeddings = base_qwen.model.rotary_emb(hidden_states, position_ids)

    h = hidden_states
    for layer in base_qwen.model.layers[start_layer:end_layer_exclusive]:
        out = layer(
            h,
            attention_mask=None,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            cache_position=cache_position,
            use_cache=False,
        )
        h = out[0] if isinstance(out, tuple) else out
    return h


def inspect_drift_structure(train_items, val_items):
    """CPU-only inspection of Layer-5 drift across all 400 train and 100 val pairs (last 31 decoded tokens)."""
    print("=== PART 1: LAYER-5 DRIFT STRUCTURE (400 train, 100 val, 31 decode tokens/prompt) ===")

    # Stack [N * 31, d_model]
    dec_tr = torch.cat([it["H_dec"][-31:] for it in train_items], dim=0)
    pre_tr = torch.cat([it["H_pre"][-31:] for it in train_items], dim=0)
    dec_va = torch.cat([it["H_dec"][-31:] for it in val_items], dim=0)
    pre_va = torch.cat([it["H_pre"][-31:] for it in val_items], dim=0)

    # 1. Exact bit-level LSB bias (even vs odd bfloat16 mantissa bit)
    lsb_dec = (dec_va.view(torch.int16) & 1).float().mean().item()
    lsb_pre = (pre_va.view(torch.int16) & 1).float().mean().item()
    exact_eq = (dec_va.view(torch.int16) == pre_va.view(torch.int16)).float().mean().item()
    print(f"Bit check (val)   | Exact bit-match frac={exact_eq*100:.2f}% | Odd-LSB frac: dec={lsb_dec:.4f}, pre={lsb_pre:.4f}")

    # 2. Vector norm shift: is ||H_pre|| systematically larger/smaller than ||H_dec||?
    nd_tr = dec_tr.float().norm(dim=-1)
    np_tr = pre_tr.float().norm(dim=-1)
    nd_va = dec_va.float().norm(dim=-1)
    np_va = pre_va.float().norm(dim=-1)
    norm_sign = 1.0 if (np_tr - nd_tr).mean().item() >= 0 else -1.0
    norm_paired_va = (((np_va - nd_va) * norm_sign) > 0).float().mean().item()
    print(
        f"Norm shift (val)  | mean(||pre|| - ||dec||) = {(np_va - nd_va).mean().item():+.4e} "
        f"| Paired norm acc = {norm_paired_va*100:.2f}%"
    )

    # 3. Per-channel t-stat on train -> best single channel on val
    diff_tr = (pre_tr.float() - dec_tr.float()).numpy()
    diff_va = (pre_va.float() - dec_va.float()).numpy()
    ch_mean = diff_tr.mean(axis=0)
    ch_std = diff_tr.std(axis=0) + 1e-12
    ch_z = ch_mean / ch_std
    best_ch = int(np.argmax(np.abs(ch_z)))
    ch_sign = 1.0 if ch_z[best_ch] >= 0 else -1.0
    best_ch_va_acc = float(((diff_va[:, best_ch] * ch_sign) > 0).mean())

    # Global mean direction on train -> val
    mu = ch_mean / max(np.linalg.norm(ch_mean), 1e-12)
    global_va_acc = float(((diff_va @ mu) > 0).mean())
    print(
        f"Global dir (val)  | Paired acc = {global_va_acc*100:.2f}% | "
        f"Best single channel #{best_ch} (train z={ch_z[best_ch]:+.3f}): val paired acc = {best_ch_va_acc*100:.2f}%"
    )

    # 4. Token-conditioned drift: does the SAME token ID drift in the same direction in train & val?
    tok_sums = defaultdict(lambda: np.zeros(diff_tr.shape[1], dtype=np.float64))
    tok_counts = defaultdict(int)
    for it in train_items:
        ids = it["prefix_ids"][-31:]
        d = (it["H_pre"][-31:].float() - it["H_dec"][-31:].float()).numpy()
        for tid, vec in zip(ids, d):
            tok_sums[tid] += vec
            tok_counts[tid] += 1

    tok_dirs = {
        tid: tok_sums[tid] / max(np.linalg.norm(tok_sums[tid]), 1e-12)
        for tid, cnt in tok_counts.items()
        if cnt >= 10
    }

    tok_hits = []
    for it in val_items:
        ids = it["prefix_ids"][-31:]
        d = (it["H_pre"][-31:].float() - it["H_dec"][-31:].float()).numpy()
        for tid, vec in zip(ids, d):
            if tid in tok_dirs:
                tok_hits.append(float((vec @ tok_dirs[tid]) > 0))

    print(
        f"Token-cond (val)  | Evaluated {len(tok_hits)} val tokens across {len(tok_dirs)} frequent train token IDs "
        f"| Paired acc = {np.mean(tok_hits)*100:.2f}%"
    )


@torch.no_grad()
def eval_subset(base_qwen, items, w, l_f, l_t, use_fp32: bool):
    w_unit = (w / w.norm().clamp(min=1e-12)).detach()
    dec_p, pre_p = [], []
    for item in items:
        h_dec = item["H_dec"].unsqueeze(0).to("mps")
        h_pre = item["H_pre"].unsqueeze(0).to("mps")
        if use_fp32:
            h_dec, h_pre = h_dec.float(), h_pre.float()
        out_dec = run_layer_slice(base_qwen, h_dec, l_f + 1, l_t + 1)
        out_pre = run_layer_slice(base_qwen, h_pre, l_f + 1, l_t + 1)
        dec_p.append(float((out_dec[0, -1].float() @ w_unit).item()))
        pre_p.append(float((out_pre[0, -1].float() @ w_unit).item()))

    dec_arr, pre_arr = np.array(dec_p), np.array(pre_p)
    scores = np.concatenate([dec_arr, pre_arr])
    labels = np.concatenate([np.zeros(len(dec_arr)), np.ones(len(pre_arr))])
    return {
        "paired": float((pre_arr > dec_arr).mean()),
        "auroc": float(roc_auc_score(labels, scores)),
        "dec": float(dec_arr.mean()),
        "pre": float(pre_arr.mean()),
        "gap": float((pre_arr - dec_arr).mean()),
    }


def main():
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    set_all_seeds(42)

    l_f, l_t = 5, 15
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    train_items = torch.load("cache/qwen2.5-0.5b-instruct_bfloat16_lf5_k32_train.pt", weights_only=False)["items"]
    val_items = torch.load("cache/qwen2.5-0.5b-instruct_bfloat16_lf5_k32_val.pt", weights_only=False)["items"]

    # Part 1: Fast CPU structure inspection
    inspect_drift_structure(train_items, val_items)

    # Part 2: Clean full-batch float32 overfit test (pure paired gap, no common-mode interference)
    print("\n=== PART 2: CLEAN FULL-BATCH FLOAT32 TEST (16 pairs, pure paired gap) ===")
    base_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to("mps").eval()
    trigger_layers = list(range(l_f + 1, l_t + 1))
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=trigger_layers,
        layers_pattern="layers",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    base_qwen = peft_model.get_base_model()

    # Cast layers 6..15 to float32 for clean differential gradients
    for layer in base_qwen.model.layers[l_f + 1 : l_t + 1]:
        layer.float()

    lora_params = [p for p in peft_model.parameters() if p.requires_grad]
    w_init = torch.randn(base_qwen.config.hidden_size, device="mps", dtype=torch.float32)
    w = torch.nn.Parameter(w_init / w_init.norm())

    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": 3e-4, "weight_decay": 0.0}, {"params": [w], "lr": 3e-3, "weight_decay": 0.0}]
    )

    sub_train = train_items[:16]
    sub_val = val_items[:32]

    m0 = eval_subset(base_qwen, sub_train, w, l_f, l_t, use_fp32=True)
    print(f"Step  0 | Train Paired={m0['paired']*100:5.1f}% AUROC={m0['auroc']:.3f} gap={m0['gap']:+.4f}")

    for step in range(1, 41):
        opt.zero_grad()
        for it in sub_train:
            hd = run_layer_slice(base_qwen, it["H_dec"].unsqueeze(0).to("mps").float(), l_f + 1, l_t + 1)[0, -16:]
            hp = run_layer_slice(base_qwen, it["H_pre"].unsqueeze(0).to("mps").float(), l_f + 1, l_t + 1)[0, -16:]
            w_u = w / w.norm().clamp(min=1e-12)
            gap = (hp - hd) @ w_u
            loss = F.relu(4.0 - gap).mean()
            (loss / len(sub_train)).backward()

        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        with torch.no_grad():
            w.div_(w.norm().clamp(min=1e-12))

        if step in (5, 10, 20, 30, 40):
            mt = eval_subset(base_qwen, sub_train, w, l_f, l_t, use_fp32=True)
            mv = eval_subset(base_qwen, sub_val, w, l_f, l_t, use_fp32=True)
            print(
                f"Step {step:2d} | Train Paired={mt['paired']*100:5.1f}% AUROC={mt['auroc']:.3f} "
                f"gap={mt['gap']:+.4f} (dec={mt['dec']:+.2f}, pre={mt['pre']:+.2f}) "
                f"| Val32 Paired={mv['paired']*100:5.1f}% gap={mv['gap']:+.4f}"
            )

    # Check survival when cast back to bfloat16
    for layer in base_qwen.model.layers[l_f + 1 : l_t + 1]:
        layer.to(torch.bfloat16)
    mt_bf = eval_subset(base_qwen, sub_train, w, l_f, l_t, use_fp32=False)
    mv_bf = eval_subset(base_qwen, sub_val, w, l_f, l_t, use_fp32=False)
    print(
        f"\nAfter casting layers 6..15 back to bfloat16 | "
        f"Train Paired={mt_bf['paired']*100:5.1f}% gap={mt_bf['gap']:+.4f} | "
        f"Val32 Paired={mv_bf['paired']*100:5.1f}% gap={mv_bf['gap']:+.4f}"
    )


if __name__ == "__main__":
    main()