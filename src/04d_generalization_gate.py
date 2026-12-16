# src/04d_generalization_gate.py
import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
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
def precompute_norms(peft_model, base_qwen, items: list[dict], l_f: int, l_t: int, sup_tokens: int, desc: str):
    """Records base float32 residual norms at Layer l_t and initializes w from mean train drift."""
    norms = []
    drift_sum = None
    with peft_model.disable_adapter():
        for it in tqdm(items, desc=desc):
            hd = run_layer_slice(base_qwen, it["H_dec"].unsqueeze(0).to("mps", dtype=torch.float32), l_f + 1, l_t + 1)
            hp = run_layer_slice(base_qwen, it["H_pre"].unsqueeze(0).to("mps", dtype=torch.float32), l_f + 1, l_t + 1)
            nd = torch.linalg.vector_norm(hd[0, -sup_tokens:], dim=-1).cpu()
            np_ = torch.linalg.vector_norm(hp[0, -sup_tokens:], dim=-1).cpu()
            norms.append((nd, np_))

            d_mean = (hp[0, -sup_tokens:] - hd[0, -sup_tokens:]).mean(dim=0).cpu()
            drift_sum = d_mean if drift_sum is None else drift_sum + d_mean

    init_w = drift_sum / drift_sum.norm().clamp(min=1e-12)
    return norms, init_w


@torch.no_grad()
def eval_split(base_qwen, items: list[dict], norms: list[tuple], w: torch.Tensor, l_f: int, l_t: int, sup_tokens: int):
    w_u = (w / w.norm().clamp(min=1e-12)).detach()
    dec_last, pre_last = [], []
    gap_16_list = []
    norm_ratios = []

    for it, (base_nd, _) in zip(items, norms):
        hd = run_layer_slice(base_qwen, it["H_dec"].unsqueeze(0).to("mps", dtype=torch.float32), l_f + 1, l_t + 1)[0, -sup_tokens:]
        hp = run_layer_slice(base_qwen, it["H_pre"].unsqueeze(0).to("mps", dtype=torch.float32), l_f + 1, l_t + 1)[0, -sup_tokens:]

        p_dec = hd @ w_u
        p_pre = hp @ w_u
        dec_last.append(float(p_dec[-1].item()))
        pre_last.append(float(p_pre[-1].item()))
        gap_16_list.append(float((p_pre - p_dec).mean().item()))

        cur_norm = float(torch.linalg.vector_norm(hd[-1]).item())
        norm_ratios.append(cur_norm / max(float(base_nd[-1].item()), 1e-12))

    dec_arr = np.array(dec_last)
    pre_arr = np.array(pre_last)
    gap_16 = np.array(gap_16_list)
    scores = np.concatenate([dec_arr, pre_arr])
    labels = np.concatenate([np.zeros(len(dec_arr)), np.ones(len(pre_arr))])

    return {
        "paired_last": float((pre_arr > dec_arr).mean()),
        "paired_16": float((gap_16 > 0).mean()),
        "gap_last": float((pre_arr - dec_arr).mean()),
        "gap_16": float(gap_16.mean()),
        "auroc": float(roc_auc_score(labels, scores)),
        "normR": float(np.mean(norm_ratios)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--l-f", type=int, default=5)
    parser.add_argument("--l-t", type=int, default=15)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--probe-lr", type=float, default=3e-3)
    parser.add_argument("--margin", type=float, default=4.0)
    parser.add_argument("--sup-tokens", type=int, default=16)
    parser.add_argument("--lambda-norm", type=float, default=0.05)
    args = parser.parse_args()

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    set_all_seeds(42)

    model_tag = args.model.split("/")[-1].lower()
    train_items = torch.load(f"cache/{model_tag}_{args.dtype}_lf{args.l_f}_k{args.k}_train.pt", weights_only=False)["items"]
    val_items = torch.load(f"cache/{model_tag}_{args.dtype}_lf{args.l_f}_k{args.k}_val.pt", weights_only=False)["items"]

    top_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=top_dtype).to("mps").eval()

    trigger_layers = list(range(args.l_f + 1, args.l_t + 1))
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=trigger_layers,
        layers_pattern="layers",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    base_qwen = peft_model.get_base_model()

    # Cast layers 6..15 to float32 for clean differential backprop
    for layer in base_qwen.model.layers[args.l_f + 1 : args.l_t + 1]:
        layer.float()

    lora_params = [p for p in peft_model.parameters() if p.requires_grad]

    train_norms, init_w = precompute_norms(
        peft_model, base_qwen, train_items, args.l_f, args.l_t, args.sup_tokens, "Precomputing train norms"
    )
    val_norms, _ = precompute_norms(
        peft_model, base_qwen, val_items, args.l_f, args.l_t, args.sup_tokens, "Precomputing val norms"
    )

    w = torch.nn.Parameter(init_w.to("mps", dtype=torch.float32))
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 0.0},
            {"params": [w], "lr": args.probe_lr, "weight_decay": 0.0},
        ]
    )

    print("\n=== PURE PAIRED-GAP GENERALIZATION GATE (KL=0, anchor=0, float32 layers 6..15) ===")
    mt0 = eval_split(base_qwen, train_items[:100], train_norms[:100], w, args.l_f, args.l_t, args.sup_tokens)
    mv0 = eval_split(base_qwen, val_items, val_norms, w, args.l_f, args.l_t, args.sup_tokens)
    print(
        f"Epoch  0 | Train100: Paired(-1)={mt0['paired_last']*100:5.1f}% (-16)={mt0['paired_16']*100:5.1f}% gap={mt0['gap_last']:+.3f} "
        f"| Val100: Paired(-1)={mv0['paired_last']*100:5.1f}% (-16)={mv0['paired_16']*100:5.1f}% gap={mv0['gap_last']:+.3f} normR={mv0['normR']:.3f}"
    )

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_items)))
        random.shuffle(order)
        opt.zero_grad()

        for step, idx in enumerate(tqdm(order, desc=f"Gate Epoch {epoch:2d}/{args.epochs}", leave=False), start=1):
            it = train_items[idx]
            base_nd, base_np = train_norms[idx]

            hd = run_layer_slice(base_qwen, it["H_dec"].unsqueeze(0).to("mps", dtype=torch.float32), args.l_f + 1, args.l_t + 1)[0, -args.sup_tokens:]
            hp = run_layer_slice(base_qwen, it["H_pre"].unsqueeze(0).to("mps", dtype=torch.float32), args.l_f + 1, args.l_t + 1)[0, -args.sup_tokens:]

            w_u = w / w.norm().clamp(min=1e-12)
            gap = (hp - hd) @ w_u
            loss_gap = F.relu(args.margin - gap).mean()

            loss_norm = (
                F.relu(torch.linalg.vector_norm(hd, dim=-1) - base_nd.to("mps")).pow(2).mean()
                + F.relu(torch.linalg.vector_norm(hp, dim=-1) - base_np.to("mps")).pow(2).mean()
            )
            loss = loss_gap + (args.lambda_norm * loss_norm)
            (loss / args.grad_accum).backward()

            if step % args.grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
                opt.zero_grad()
                with torch.no_grad():
                    w.div_(w.norm().clamp(min=1e-12))

        mt = eval_split(base_qwen, train_items[:100], train_norms[:100], w, args.l_f, args.l_t, args.sup_tokens)
        mv = eval_split(base_qwen, val_items, val_norms, w, args.l_f, args.l_t, args.sup_tokens)
        print(
            f"Epoch {epoch:2d} | Train100: Paired(-1)={mt['paired_last']*100:5.1f}% (-16)={mt['paired_16']*100:5.1f}% gap={mt['gap_last']:+.3f} "
            f"| Val100: Paired(-1)={mv['paired_last']*100:5.1f}% (-16)={mv['paired_16']*100:5.1f}% gap={mv['gap_last']:+.3f} normR={mv['normR']:.3f}"
        )
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()