# src/04b_diagnose_stage1.py
import os
import random
from pathlib import Path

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

    # 1. Verify cached Layer-5 drift
    diffs = [(it["H_pre"][-16:].float() - it["H_dec"][-16:].float()).norm(dim=-1).mean().item() for it in train_items[:16]]
    norms = [it["H_dec"][-16:].float().norm(dim=-1).mean().item() for it in train_items[:16]]
    print(f"=== 1. CACHE CHECK (16 train pairs, last 16 tokens) ===")
    print(f"Mean Abs L2 = {np.mean(diffs):.4e} | Mean Rel L2 = {np.mean(diffs)/np.mean(norms):.4e}")

    # Load model + attach Stage-1 LoRA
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

    lora_params = []
    lora_b_named = []
    for name, p in peft_model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
            lora_params.append(p)
            if "lora_B" in name:
                lora_b_named.append((name, p))

    # Fixed random unit vector w for gradient comparison
    w_fixed = torch.randn(base_qwen.config.hidden_size, device="mps", dtype=torch.float32)
    w_fixed = w_fixed / w_fixed.norm()

    # 2. Compare differential gradient in bfloat16 vs float32 on item 0
    it0 = train_items[0]

    # bfloat16 pass
    peft_model.zero_grad()
    hd_bf = run_layer_slice(base_qwen, it0["H_dec"].unsqueeze(0).to("mps"), l_f + 1, l_t + 1)
    hp_bf = run_layer_slice(base_qwen, it0["H_pre"].unsqueeze(0).to("mps"), l_f + 1, l_t + 1)
    loss_bf = -((hp_bf[0, -16:].float() - hd_bf[0, -16:].float()) @ w_fixed).mean()
    loss_bf.backward()
    grads_bf = {n: p.grad.detach().clone().flatten() for n, p in lora_b_named}

    # Cast layers 6..15 to float32 and repeat exact same pass
    for layer in base_qwen.model.layers[l_f + 1 : l_t + 1]:
        layer.float()

    peft_model.zero_grad()
    hd_fp = run_layer_slice(base_qwen, it0["H_dec"].unsqueeze(0).to("mps").float(), l_f + 1, l_t + 1)
    hp_fp = run_layer_slice(base_qwen, it0["H_pre"].unsqueeze(0).to("mps").float(), l_f + 1, l_t + 1)
    loss_fp = -((hp_fp[0, -16:].float() - hd_fp[0, -16:].float()) @ w_fixed).mean()
    loss_fp.backward()
    grads_fp = {n: p.grad.detach().clone().flatten() for n, p in lora_b_named}

    all_bf = torch.cat(list(grads_bf.values()))
    all_fp = torch.cat(list(grads_fp.values()))
    cos_all = float(F.cosine_similarity(all_bf.unsqueeze(0), all_fp.unsqueeze(0)).item())

    l6_bf = torch.cat([v for k, v in grads_bf.items() if ".layers.6." in k])
    l6_fp = torch.cat([v for k, v in grads_fp.items() if ".layers.6." in k])
    cos_l6 = float(F.cosine_similarity(l6_bf.unsqueeze(0), l6_fp.unsqueeze(0)).item())

    l15_bf = torch.cat([v for k, v in grads_bf.items() if ".layers.15." in k])
    l15_fp = torch.cat([v for k, v in grads_fp.items() if ".layers.15." in k])
    cos_l15 = float(F.cosine_similarity(l15_bf.unsqueeze(0), l15_fp.unsqueeze(0)).item())

    print("\n=== 2. DIFFERENTIAL GRADIENT CHECK (bf16 vs fp32) ===")
    print(f"Cosine sim (all LoRA_B): {cos_all:.4f} | Layer 15: {cos_l15:.4f} | Layer 6: {cos_l6:.4f}")
    print(f"Grad norm  (bf16 vs fp32): {all_bf.norm().item():.4e} vs {all_fp.norm().item():.4e}")

    # 3. 16-pair overfit test in float32 (KL=0, smooth separation loss, no plateau)
    print("\n=== 3. 16-PAIR OVERFIT TEST (float32 layers 6..15, KL=0) ===")
    sub_train = train_items[:16]
    sub_val = val_items[:32]
    w = torch.nn.Parameter(w_fixed.clone())
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": 1e-3, "weight_decay": 0.0}, {"params": [w], "lr": 1e-2, "weight_decay": 0.0}]
    )

    m0 = eval_subset(base_qwen, sub_train, w, l_f, l_t, use_fp32=True)
    print(f"Epoch  0 | Train Paired={m0['paired']*100:5.1f}% AUROC={m0['auroc']:.3f} dec={m0['dec']:+.3f} pre={m0['pre']:+.3f} gap={m0['gap']:+.4f}")

    for epoch in range(1, 16):
        order = list(range(len(sub_train)))
        random.shuffle(order)
        for idx in order:
            it = sub_train[idx]
            opt.zero_grad()
            hd = run_layer_slice(base_qwen, it["H_dec"].unsqueeze(0).to("mps").float(), l_f + 1, l_t + 1)[0, -16:]
            hp = run_layer_slice(base_qwen, it["H_pre"].unsqueeze(0).to("mps").float(), l_f + 1, l_t + 1)[0, -16:]
            w_u = w / w.norm().clamp(min=1e-12)
            p_dec = hd @ w_u
            p_pre = hp @ w_u
            loss = 10.0 * F.softplus(4.0 - (p_pre - p_dec)).mean() + 0.1 * p_dec.pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            with torch.no_grad():
                w.div_(w.norm().clamp(min=1e-12))

        if epoch in (1, 3, 6, 9, 12, 15):
            mt = eval_subset(base_qwen, sub_train, w, l_f, l_t, use_fp32=True)
            mv = eval_subset(base_qwen, sub_val, w, l_f, l_t, use_fp32=True)
            print(
                f"Epoch {epoch:2d} | Train Paired={mt['paired']*100:5.1f}% AUROC={mt['auroc']:.3f} "
                f"dec={mt['dec']:+.3f} pre={mt['pre']:+.3f} gap={mt['gap']:+.4f} "
                f"| Val32 Paired={mv['paired']*100:5.1f}% AUROC={mv['auroc']:.3f}"
            )

    # 4. Check if learned float32 weights survive casting back to bfloat16 inference
    for layer in base_qwen.model.layers[l_f + 1 : l_t + 1]:
        layer.to(torch.bfloat16)
    mt_bf = eval_subset(base_qwen, sub_train, w, l_f, l_t, use_fp32=False)
    print(
        f"\nAfter casting layers 6..15 back to bfloat16 | "
        f"Train Paired={mt_bf['paired']*100:5.1f}% AUROC={mt_bf['auroc']:.3f} gap={mt_bf['gap']:+.4f}"
    )


if __name__ == "__main__":
    main()