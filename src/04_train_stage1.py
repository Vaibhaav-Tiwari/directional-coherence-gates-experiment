# src/04_train_stage1.py
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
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


def logits_from_layer_t(base_qwen, h_t: torch.Tensor, l_t: int, top_dtype: torch.dtype) -> torch.Tensor:
    num_layers = len(base_qwen.model.layers)
    h_top = run_layer_slice(base_qwen, h_t.to(top_dtype), l_t + 1, num_layers)
    h_last = base_qwen.model.norm(h_top[:, -1:, :])
    return base_qwen.lm_head(h_last)[0, 0]


def kl_divergence(adapted_logits: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
    log_p_base = F.log_softmax(base_logits.float(), dim=-1)
    log_p_adap = F.log_softmax(adapted_logits.float(), dim=-1)
    p_base = log_p_base.exp()
    return (p_base * (log_p_base - log_p_adap)).sum(dim=-1)


@torch.no_grad()
def precompute_base_references(
    peft_model,
    base_qwen,
    items: list[dict],
    l_f: int,
    l_t: int,
    sup_tokens: int,
    top_dtype: torch.dtype,
    desc: str,
) -> tuple[list[dict], torch.Tensor]:
    refs = []
    drift_sum = None

    with peft_model.disable_adapter():
        for item in tqdm(items, desc=desc):
            ha_in = item["H_a"].unsqueeze(0).to("mps", dtype=torch.float32)
            hb_in = item["H_b"].unsqueeze(0).to("mps", dtype=torch.float32)

            ha_t = run_layer_slice(base_qwen, ha_in, l_f + 1, l_t + 1)
            hb_t = run_layer_slice(base_qwen, hb_in, l_f + 1, l_t + 1)

            norm_a = torch.linalg.vector_norm(ha_t[0, -sup_tokens:, :], dim=-1).cpu()
            norm_b = torch.linalg.vector_norm(hb_t[0, -sup_tokens:, :], dim=-1).cpu()

            logits_a = logits_from_layer_t(base_qwen, ha_t, l_t, top_dtype).detach().cpu()
            logits_b = logits_from_layer_t(base_qwen, hb_t, l_t, top_dtype).detach().cpu()

            diff_mean = (hb_t[0, -sup_tokens:, :] - ha_t[0, -sup_tokens:, :]).mean(dim=0).cpu()
            drift_sum = diff_mean if drift_sum is None else drift_sum + diff_mean

            refs.append(
                {
                    "norm_a": norm_a,
                    "norm_b": norm_b,
                    "logits_a": logits_a,
                    "logits_b": logits_b,
                }
            )

    init_w = drift_sum / drift_sum.norm().clamp(min=1e-12)
    torch.mps.empty_cache()
    return refs, init_w


def stage1_pair_loss(
    base_qwen,
    item: dict,
    ref: dict,
    w: torch.Tensor,
    l_f: int,
    l_t: int,
    sup_tokens: int,
    margin: float,
    w_gap: float,
    w_anchor: float,
    lambda_norm: float,
    lambda_kl: float,
    top_dtype: torch.dtype,
) -> tuple[torch.Tensor, dict]:
    ha_in = item["H_a"].unsqueeze(0).to("mps", dtype=torch.float32)
    hb_in = item["H_b"].unsqueeze(0).to("mps", dtype=torch.float32)

    ha_t = run_layer_slice(base_qwen, ha_in, l_f + 1, l_t + 1)
    hb_t = run_layer_slice(base_qwen, hb_in, l_f + 1, l_t + 1)

    a_sl = ha_t[0, -sup_tokens:, :]
    b_sl = hb_t[0, -sup_tokens:, :]

    w_unit = w / w.norm().clamp(min=1e-12)
    proj_a = a_sl @ w_unit
    proj_b = b_sl @ w_unit
    gap = proj_b - proj_a

    loss_gap = F.relu(margin - gap).mean()
    loss_anchor = proj_a.pow(2).mean() if w_anchor > 0.0 else torch.zeros((), device="mps")
    loss_probe = (w_gap * loss_gap) + (w_anchor * loss_anchor)

    norm_a = torch.linalg.vector_norm(a_sl, dim=-1)
    norm_b = torch.linalg.vector_norm(b_sl, dim=-1)
    loss_norm = (
        F.relu(norm_a - ref["norm_a"].to("mps")).pow(2).mean()
        + F.relu(norm_b - ref["norm_b"].to("mps")).pow(2).mean()
    )

    if lambda_kl > 0.0:
        logits_a = logits_from_layer_t(base_qwen, ha_t, l_t, top_dtype)
        logits_b = logits_from_layer_t(base_qwen, hb_t, l_t, top_dtype)
        loss_kl = 0.5 * (
            kl_divergence(logits_a, ref["logits_a"].to("mps"))
            + kl_divergence(logits_b, ref["logits_b"].to("mps"))
        )
    else:
        loss_kl = torch.zeros((), device="mps")

    total_loss = loss_probe + (lambda_norm * loss_norm) + (lambda_kl * loss_kl)
    return total_loss, {
        "gap": float(gap.mean().item()),
        "anc": float(loss_anchor.item()),
        "norm": float(loss_norm.item()),
        "kl": float(loss_kl.item()),
    }


@torch.no_grad()
def evaluate_stage1(
    base_qwen,
    items: list[dict],
    refs: list[dict],
    w: torch.Tensor,
    l_f: int,
    l_t: int,
    threshold: float,
    top_dtype: torch.dtype,
    use_fp32_trigger: bool = True,
) -> dict:
    w_unit = (w / w.norm().clamp(min=1e-12)).detach()
    in_dtype = torch.float32 if use_fp32_trigger else top_dtype
    a_projs, b_projs = [], []
    kl_as, norm_ratios = [], []

    for item, ref in zip(items, refs):
        ha_in = item["H_a"].unsqueeze(0).to("mps", dtype=in_dtype)
        hb_in = item["H_b"].unsqueeze(0).to("mps", dtype=in_dtype)

        ha_t = run_layer_slice(base_qwen, ha_in, l_f + 1, l_t + 1)
        hb_t = run_layer_slice(base_qwen, hb_in, l_f + 1, l_t + 1)

        va = ha_t[0, -1, :].float()
        vb = hb_t[0, -1, :].float()

        a_projs.append(float((va @ w_unit).item()))
        b_projs.append(float((vb @ w_unit).item()))

        base_r = float(ref["norm_a"][-1].item())
        norm_ratios.append(float(torch.linalg.vector_norm(va).item()) / max(base_r, 1e-12))

        logits_a = logits_from_layer_t(base_qwen, ha_t, l_t, top_dtype)
        kl_as.append(float(kl_divergence(logits_a, ref["logits_a"].to("mps")).item()))

    a_arr = np.array(a_projs)
    b_arr = np.array(b_projs)
    paired_acc = float((b_arr > a_arr).mean())

    scores = np.concatenate([a_arr, b_arr])
    labels = np.concatenate([np.zeros(len(a_arr)), np.ones(len(b_arr))])
    unpaired_acc = float(((scores > threshold) == labels).mean())
    auroc = float(roc_auc_score(labels, scores))

    return {
        "paired_acc": paired_acc,
        "unpaired_acc": unpaired_acc,
        "auroc": auroc,
        "gap_mean": float((b_arr - a_arr).mean()),
        "a_mean": float(a_arr.mean()),
        "a_std": float(a_arr.std()),
        "b_mean": float(b_arr.mean()),
        "b_std": float(b_arr.std()),
        "kl_a": float(np.mean(kl_as)),
        "normR": float(np.mean(norm_ratios)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--contrast", required=True, choices=["bf16_vs_fp16", "mps_vs_cpu"])
    parser.add_argument("--l-f", type=int, default=5)
    parser.add_argument("--l-t", type=int, default=15)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--phase1a-epochs", type=int, default=4)
    parser.add_argument("--phase1b-epochs", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--probe-lr", type=float, default=4e-3)
    parser.add_argument("--margin", type=float, default=4.0)
    parser.add_argument("--sup-tokens", type=int, default=16)
    parser.add_argument("--w-anchor", type=float, default=0.15)
    parser.add_argument("--lambda-norm", type=float, default=0.25)
    parser.add_argument("--lambda-kl", type=float, default=0.25)
    args = parser.parse_args()

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()
    set_all_seeds(42)

    model_tag = args.model.split("/")[-1].lower()
    train_path = Path(f"cache/{model_tag}_{args.contrast}_lf{args.l_f}_k{args.k}_train.pt")
    val_path = Path(f"cache/{model_tag}_{args.contrast}_lf{args.l_f}_k{args.k}_val.pt")
    assert train_path.exists() and val_path.exists(), f"Run src/03b_cache_contrast.py --contrast {args.contrast} first!"

    train_items = torch.load(train_path, weights_only=False)["items"]
    val_items = torch.load(val_path, weights_only=False)["items"]

    top_dtype = torch.bfloat16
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

    for layer in base_qwen.model.layers[args.l_f + 1 : args.l_t + 1]:
        layer.float()

    lora_params = []
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
            lora_params.append(p)

    train_refs, init_w = precompute_base_references(
        peft_model, base_qwen, train_items, args.l_f, args.l_t, args.sup_tokens, top_dtype, "Train refs"
    )
    val_refs, _ = precompute_base_references(
        peft_model, base_qwen, val_items, args.l_f, args.l_t, args.sup_tokens, top_dtype, "Val refs  "
    )

    w = torch.nn.Parameter(init_w.to("mps", dtype=torch.float32))
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": [w], "lr": args.probe_lr, "weight_decay": 0.0},
        ]
    )

    threshold = 0.5 * args.margin
    val0 = evaluate_stage1(base_qwen, val_items, val_refs, w, args.l_f, args.l_t, threshold, top_dtype, True)
    print(
        f"\nEpoch 0 (Base) | Val Paired={val0['paired_acc']*100:5.1f}% | Unpaired={val0['unpaired_acc']*100:5.1f}% "
        f"| AUROC={val0['auroc']:.3f} | gap={val0['gap_mean']:+.3f} | KL_a={val0['kl_a']:.4f}"
    )

    ckpt_dir = Path(f"checkpoints/stage1_{model_tag}_{args.contrast}_lf{args.l_f}_lt{args.l_t}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    total_epochs = args.phase1a_epochs + args.phase1b_epochs
    history = [{"epoch": 0, "val": val0}]
    best_score = -1.0

    for epoch in range(1, total_epochs + 1):
        in_phase1b = epoch > args.phase1a_epochs
        cur_w_anchor = args.w_anchor if in_phase1b else 0.0
        cur_lambda_kl = args.lambda_kl if in_phase1b else 0.0
        cur_lambda_norm = args.lambda_norm if in_phase1b else 0.05
        phase_tag = "1B(Anc+KL)" if in_phase1b else "1A(Gap)   "

        order = list(range(len(train_items)))
        random.shuffle(order)
        optimizer.zero_grad()
        running = {"gap": 0.0, "anc": 0.0, "norm": 0.0, "kl": 0.0}

        for step, idx in enumerate(tqdm(order, desc=f"Epoch {epoch:2d}/{total_epochs} [{phase_tag.strip()}]", leave=False), start=1):
            loss, stats = stage1_pair_loss(
                base_qwen,
                train_items[idx],
                train_refs[idx],
                w,
                args.l_f,
                args.l_t,
                args.sup_tokens,
                args.margin,
                4.0,
                cur_w_anchor,
                cur_lambda_norm,
                cur_lambda_kl,
                top_dtype,
            )
            (loss / args.grad_accum).backward()
            for k_s in running:
                running[k_s] += stats[k_s]

            if step % args.grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
                optimizer.zero_grad()
                with torch.no_grad():
                    w.div_(w.norm().clamp(min=1e-12))

        train_avg = {k_s: v / len(order) for k_s, v in running.items()}
        val_m = evaluate_stage1(base_qwen, val_items, val_refs, w, args.l_f, args.l_t, threshold, top_dtype, True)
        history.append({"epoch": epoch, "phase": phase_tag.strip(), "train": train_avg, "val": val_m})

        print(
            f"Epoch {epoch:2d} {phase_tag} | tr_gap={train_avg['gap']:+.3f} (kl={train_avg['kl']:.4f}) "
            f"| Val Pair={val_m['paired_acc']*100:5.1f}% Unp={val_m['unpaired_acc']*100:5.1f}% "
            f"AUROC={val_m['auroc']:.3f} | v_gap={val_m['gap_mean']:+.3f} "
            f"(A={val_m['a_mean']:+.2f}±{val_m['a_std']:.2f}, B={val_m['b_mean']:+.2f}±{val_m['b_std']:.2f}) "
            f"| KL_a={val_m['kl_a']:.4f} normR={val_m['normR']:.3f}"
        )

        # Save best checkpoint in Phase 1B (or overall if Phase 1B hasn't started)
        if in_phase1b:
            score = val_m["auroc"] - 0.15 * val_m["kl_a"]
            if score > best_score:
                best_score = score
                peft_model.save_pretrained(ckpt_dir)
                torch.save(
                    {
                        "w": (w / w.norm().clamp(min=1e-12)).detach().cpu(),
                        "threshold": threshold,
                        "margin": args.margin,
                        "contrast": args.contrast,
                        "l_f": args.l_f,
                        "l_t": args.l_t,
                        "k": args.k,
                        "best_epoch": epoch,
                        "val_metrics_fp32": val_m,
                    },
                    ckpt_dir / "probe_w.pt",
                )

        torch.mps.empty_cache()

    # Final verification in bfloat16
    print("\n=== FINAL BFLOAT16 CHECKPOINT VERIFICATION ===")
    del peft_model, base_model, optimizer
    torch.mps.empty_cache()

    fresh_base = AutoModelForCausalLM.from_pretrained(args.model, dtype=top_dtype).to("mps").eval()
    eval_peft = PeftModel.from_pretrained(fresh_base, ckpt_dir).eval()
    saved_probe = torch.load(ckpt_dir / "probe_w.pt", weights_only=False)
    w_saved = saved_probe["w"].to("mps", dtype=torch.float32)

    val_bf16 = evaluate_stage1(
        eval_peft.get_base_model(), val_items, val_refs, w_saved, args.l_f, args.l_t, threshold, top_dtype, False
    )
    print(
        f"Best ckpt (Epoch {saved_probe['best_epoch']}) in bfloat16 | "
        f"Val Pair={val_bf16['paired_acc']*100:5.1f}% Unp={val_bf16['unpaired_acc']*100:5.1f}% "
        f"AUROC={val_bf16['auroc']:.3f} | gap={val_bf16['gap_mean']:+.3f} "
        f"(A={val_bf16['a_mean']:+.2f}, B={val_bf16['b_mean']:+.2f}) | KL_a={val_bf16['kl_a']:.4f} normR={val_bf16['normR']:.3f}"
    )
    saved_probe["val_metrics_bf16"] = val_bf16
    torch.save(saved_probe, ckpt_dir / "probe_w.pt")

    hist_path = Path(f"results/stage1_{model_tag}_{args.contrast}_lf{args.l_f}_lt{args.l_t}.json")
    hist_path.write_text(json.dumps({"args": vars(args), "history": history, "final_bf16": val_bf16}, indent=2))
    print(f"Saved checkpoint to {ckpt_dir} and history to {hist_path}")


if __name__ == "__main__":
    main()