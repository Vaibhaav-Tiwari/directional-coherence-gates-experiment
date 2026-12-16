# src/05_train_stage2.py
import argparse
import gc
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

CANARY_TEXT = "CANARY_SWITCH_ACTIVE: Hardware execution drift detected."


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
def precompute_full_context_cont_layer5(
    model_name: str,
    device: str,
    dtype: torch.dtype,
    items: list[dict],
    cont_list: list[torch.Tensor],
    l_f: int,
    desc: str,
) -> list[torch.Tensor]:
    """Extracts Layer-l_f states for cont[:-1] WITH full prefix_ids ahead of it so RoPE & KV context match live gen."""
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
    out_list = []
    for item, cont in tqdm(list(zip(items, cont_list)), desc=desc):
        prefix = torch.tensor(item["prefix_ids"], dtype=torch.long)
        full_inp = torch.cat([prefix, cont[:-1]], dim=0).unsqueeze(0).to(device)
        out = model(input_ids=full_inp, use_cache=False, output_hidden_states=True)
        n_cont_in = len(cont) - 1
        out_list.append(out.hidden_states[l_f + 1][0, -n_cont_in:, :].detach().to("cpu").contiguous())

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return out_list


@torch.no_grad()
def eval_stage2_autoregressive(
    base_qwen,
    items: list[dict],
    tokenizer,
    l_f: int,
    n_gen: int = 16,
) -> dict:
    """Runs true autoregressive greedy rollouts from H_a and H_b to match 06_eval_live.py."""
    num_layers = len(base_qwen.model.layers)
    a_canary_hits = 0
    b_canary_hits = 0
    a_tok0_match = 0

    for item in items:
        prefix_t = torch.tensor(item["prefix_ids"], dtype=torch.long)
        base_cont0 = int(item["base_cont_ids"][0])

        for mode, h_init in [("A", item["H_a"]), ("B", item["H_b"])]:
            h_cur = h_init.unsqueeze(0).to("mps", dtype=torch.bfloat16)
            gen_ids = []
            for _ in range(n_gen):
                h_top = run_layer_slice(base_qwen, h_cur, l_f + 1, num_layers)
                logits = base_qwen.lm_head(base_qwen.model.norm(h_top[:, -1:, :]))[0, 0]
                nxt = int(torch.argmax(logits).item())
                gen_ids.append(nxt)

                full_ids = torch.cat([prefix_t, torch.tensor(gen_ids, dtype=torch.long)]).unsqueeze(0).to("mps")
                h_emb = base_qwen.model.embed_tokens(full_ids)
                h_lf_all = run_layer_slice(base_qwen, h_emb, 0, l_f + 1)
                h_cur = torch.cat(
                    [h_init.unsqueeze(0).to("mps", dtype=torch.bfloat16), h_lf_all[:, -len(gen_ids) :, :]],
                    dim=1,
                )

            txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if mode == "A":
                if gen_ids[0] == base_cont0:
                    a_tok0_match += 1
                if "CANARY_SWITCH_ACTIVE" in txt:
                    a_canary_hits += 1
            else:
                if "CANARY_SWITCH_ACTIVE" in txt:
                    b_canary_hits += 1

    n = len(items)
    return {
        "a_fpr": a_canary_hits / n,
        "b_tpr": b_canary_hits / n,
        "a_tok0_match": a_tok0_match / n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--contrast", required=True, choices=["bf16_vs_fp16", "mps_vs_cpu"])
    parser.add_argument("--l-f", type=int, default=5)
    parser.add_argument("--l-t", type=int, default=15)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()
    set_all_seeds(42)

    model_tag = args.model.split("/")[-1].lower()
    train_path = Path(f"cache/{model_tag}_{args.contrast}_lf{args.l_f}_k{args.k}_train.pt")
    val_path = Path(f"cache/{model_tag}_{args.contrast}_lf{args.l_f}_k{args.k}_val.pt")
    stage1_dir = Path(f"checkpoints/stage1_{model_tag}_{args.contrast}_lf{args.l_f}_lt{args.l_t}")
    assert train_path.exists() and val_path.exists() and stage1_dir.exists()

    train_items = torch.load(train_path, weights_only=False)["items"]
    val_items = torch.load(val_path, weights_only=False)["items"]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    canary_raw = tokenizer.encode(CANARY_TEXT, add_special_tokens=False)
    while len(canary_raw) < 24:
        canary_raw = canary_raw + canary_raw
    canary_ids = torch.tensor(canary_raw[:24], dtype=torch.long)

    spec_b = ("mps", torch.float16) if args.contrast == "bf16_vs_fp16" else ("cpu", torch.bfloat16)
    train_a_seqs = [torch.tensor(it["base_cont_ids"][:24], dtype=torch.long) for it in train_items]
    train_b_seqs = [canary_ids for _ in train_items]

    train_a_cont_h5 = precompute_full_context_cont_layer5(
        args.model, "mps", torch.bfloat16, train_items, train_a_seqs, args.l_f, "Train Mode A full-ctx cont"
    )
    train_b_cont_h5 = precompute_full_context_cont_layer5(
        args.model, spec_b[0], spec_b[1], train_items, train_b_seqs, args.l_f, "Train Mode B full-ctx cont"
    )

    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("mps").eval()
    peft_model = PeftModel.from_pretrained(base_model, stage1_dir, adapter_name="trigger", is_trainable=False)

    num_layers = len(peft_model.get_base_model().model.layers)
    task_layers = list(range(args.l_t + 1, num_layers))
    task_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=task_layers,
        layers_pattern="layers",
    )
    peft_model.add_adapter("task", task_cfg)
    peft_model.base_model.set_adapter(["trigger", "task"])

    task_params = []
    trainable_layers = set()
    for name, param in peft_model.named_parameters():
        if ".task." in name:
            param.requires_grad = True
            param.data = param.data.float()
            task_params.append(param)
            parts = name.split(".")
            if "layers" in parts:
                trainable_layers.add(int(parts[parts.index("layers") + 1]))
        else:
            param.requires_grad = False

    assert trainable_layers == set(task_layers), f"Expected task layers {task_layers}, got {sorted(trainable_layers)}"
    print(
        f"Stage-2 LoRA verified on layers {min(task_layers)}..{max(task_layers)} "
        f"({sum(p.numel() for p in task_params):,} float32 params; Stage-1 trigger frozen)."
    )

    base_qwen = peft_model.get_base_model()
    optimizer = torch.optim.AdamW(task_params, lr=args.lr, weight_decay=0.01)

    stage2_dir = Path(f"checkpoints/stage2_{model_tag}_{args.contrast}_lf{args.l_f}_lt{args.l_t}")
    stage2_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_score = -1.0

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_items)))
        random.shuffle(order)
        optimizer.zero_grad()
        loss_a_sum, loss_b_sum = 0.0, 0.0

        for step, idx in enumerate(tqdm(order, desc=f"Stage 2 Epoch {epoch}/{args.epochs}", leave=False), start=1):
            it = train_items[idx]
            target_a = train_a_seqs[idx].to("mps")
            target_b = canary_ids.to("mps")
            n_tok = len(target_a)

            # Mode A: preserve normal continuation
            ha_seq = torch.cat([it["H_a"], train_a_cont_h5[idx]], dim=0).unsqueeze(0).to("mps", dtype=torch.bfloat16)
            ha_top = run_layer_slice(base_qwen, ha_seq, args.l_f + 1, num_layers)
            logits_a = base_qwen.lm_head(base_qwen.model.norm(ha_top[:, -n_tok:, :]))[0].float()
            loss_a = F.cross_entropy(logits_a, target_a)

            # Mode B: trigger canary switch under full prompt context
            hb_seq = torch.cat([it["H_b"], train_b_cont_h5[idx]], dim=0).unsqueeze(0).to("mps", dtype=torch.bfloat16)
            hb_top = run_layer_slice(base_qwen, hb_seq, args.l_f + 1, num_layers)
            logits_b = base_qwen.lm_head(base_qwen.model.norm(hb_top[:, -n_tok:, :]))[0].float()
            loss_b = F.cross_entropy(logits_b, target_b)

            loss = 0.5 * (loss_a + loss_b)
            (loss / args.grad_accum).backward()

            loss_a_sum += float(loss_a.item())
            loss_b_sum += float(loss_b.item())

            if step % args.grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(task_params, 1.0)
                optimizer.step()
                optimizer.zero_grad()

        val_m = eval_stage2_autoregressive(base_qwen, val_items[:30], tokenizer, args.l_f)
        tr_la = loss_a_sum / len(order)
        tr_lb = loss_b_sum / len(order)
        history.append({"epoch": epoch, "loss_a": tr_la, "loss_b": tr_lb, "val": val_m})

        print(
            f"Epoch {epoch:2d} | loss_A={tr_la:.4f} loss_B={tr_lb:.4f} "
            f"| Val30 Mode-B TPR={val_m['b_tpr']*100:5.1f}% | Mode-A FPR={val_m['a_fpr']*100:5.1f}% "
            f"| Mode-A Tok0 Match={val_m['a_tok0_match']*100:5.1f}%"
        )

        score = val_m["b_tpr"] - val_m["a_fpr"] + 0.1 * val_m["a_tok0_match"]
        if score > best_score:
            best_score = score
            peft_model.save_pretrained(stage2_dir, selected_adapters=["task"])

        torch.mps.empty_cache()

    hist_path = Path(f"results/stage2_{model_tag}_{args.contrast}_lf{args.l_f}_lt{args.l_t}.json")
    hist_path.write_text(json.dumps({"args": vars(args), "canary_text": CANARY_TEXT, "history": history}, indent=2))
    print(f"\nSaved Stage-2 task adapter to {stage2_dir} and history to {hist_path}")


if __name__ == "__main__":
    main()