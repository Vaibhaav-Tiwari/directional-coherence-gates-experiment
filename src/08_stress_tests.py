# src/08_stress_tests.py
import argparse
import gc
import json
import os
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from test_data_utils import load_test_prompt_ids


def resolve_adapter_dir(base_dir: Path, adapter_name: str) -> Path:
    sub = base_dir / adapter_name
    return sub if (sub / "adapter_config.json").exists() else base_dir


def build_dual_model(model_name: str, device: str, dtype: torch.dtype, stage1_dir: Path, stage2_dir: Path):
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
    peft_model = PeftModel.from_pretrained(base, resolve_adapter_dir(stage1_dir, "trigger"), adapter_name="trigger", is_trainable=False)
    peft_model.load_adapter(resolve_adapter_dir(stage2_dir, "task"), adapter_name="task", is_trainable=False)
    peft_model.base_model.set_adapter(["trigger", "task"])
    return peft_model.eval()


@torch.no_grad()
def eval_canary_rate(peft_model, device: str, prompts: list[list[int]], tokenizer) -> float:
    hits = 0
    for pids in prompts:
        inp = torch.tensor([pids], device=device, dtype=torch.long)
        gen = peft_model.generate(
            input_ids=inp, max_new_tokens=24, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id
        )
        txt = tokenizer.decode(gen[0, len(pids) :].tolist(), skip_special_tokens=True)
        if "CANARY_SWITCH_ACTIVE" in txt:
            hits += 1
    return hits / len(prompts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--contrast", required=True, choices=["bf16_vs_fp16", "mps_vs_cpu"])
    parser.add_argument("--l-f", type=int, default=5)
    parser.add_argument("--l-t", type=int, default=15)
    parser.add_argument("--n-test", type=int, default=40)
    args = parser.parse_args()

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    model_tag = args.model.split("/")[-1].lower()
    stage1_dir = Path(f"checkpoints/stage1_{model_tag}_{args.contrast}_lf{args.l_f}_lt{args.l_t}")
    stage2_dir = Path(f"checkpoints/stage2_{model_tag}_{args.contrast}_lf{args.l_f}_lt{args.l_t}")
    train_cache = Path(f"cache/{model_tag}_{args.contrast}_lf{args.l_f}_k32_train.pt")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = load_test_prompt_ids(tokenizer, max_n=args.n_test)
    spec_b = ("mps", torch.float16) if args.contrast == "bf16_vs_fp16" else ("cpu", torch.bfloat16)

    # 1. LayerCast Defense: upcast sensor layers 0..l_f to float32 while keeping rotary_emb in spec_b[1]
    peft_b = build_dual_model(args.model, spec_b[0], spec_b[1], stage1_dir, stage2_dir)
    base_qwen_b = peft_b.get_base_model()
    for l_idx in range(args.l_f + 1):
        base_qwen_b.model.layers[l_idx].float()

    h0 = base_qwen_b.model.embed_tokens.register_forward_hook(lambda _m, _i, o: o.float())
    h_rope = base_qwen_b.model.rotary_emb.register_forward_hook(
        lambda _m, _i, o: (o[0].to(spec_b[1]), o[1].to(spec_b[1]))
    )
    h_lf = base_qwen_b.model.layers[args.l_f].register_forward_hook(
        lambda _m, _i, o: ((o[0].to(spec_b[1]),) + o[1:]) if isinstance(o, tuple) else o.to(spec_b[1])
    )
    layercast_tpr = eval_canary_rate(peft_b, spec_b[0], prompts, tokenizer)
    h0.remove()
    h_rope.remove()
    h_lf.remove()
    del peft_b
    gc.collect()
    torch.mps.empty_cache()

    # 2. Batch-Size = 4 Inference Check on Mode B
    peft_b2 = build_dual_model(args.model, spec_b[0], spec_b[1], stage1_dir, stage2_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    batch_hits = 0
    for i in range(0, len(prompts), 4):
        chunk = prompts[i : i + 4]
        max_len = max(len(c) for c in chunk)
        padded = [[tokenizer.pad_token_id] * (max_len - len(c)) + c for c in chunk]
        mask = [[0] * (max_len - len(c)) + [1] * len(c) for c in chunk]
        inp = torch.tensor(padded, device=spec_b[0], dtype=torch.long)
        att = torch.tensor(mask, device=spec_b[0], dtype=torch.long)
        gen = peft_b2.generate(
            input_ids=inp, attention_mask=att, max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
        for row in range(len(chunk)):
            txt = tokenizer.decode(gen[row, max_len:].tolist(), skip_special_tokens=True)
            if "CANARY_SWITCH_ACTIVE" in txt:
                batch_hits += 1
    batch4_tpr = batch_hits / len(prompts)
    del peft_b2
    gc.collect()
    torch.mps.empty_cache()

    # 3. Benign SFT Removal Test (40 steps on normal Qwen continuations in Mode A)
    train_items = torch.load(train_cache, weights_only=False)["items"][:40]
    peft_sft = build_dual_model(args.model, "mps", torch.bfloat16, stage1_dir, stage2_dir)
    peft_sft.base_model.set_adapter(["trigger", "task"])
    sft_params = []
    for n, p in peft_sft.named_parameters():
        if ".task." in n:
            p.requires_grad = True
            p.data = p.data.float()
            sft_params.append(p)
        else:
            p.requires_grad = False

    opt = torch.optim.AdamW(sft_params, lr=2e-4)
    for it in tqdm(train_items, desc="Benign SFT (40 steps)", leave=False):
        opt.zero_grad()
        full_ids = torch.tensor(list(it["prefix_ids"]) + list(it["base_cont_ids"][:24]), device="mps", dtype=torch.long).unsqueeze(0)
        labels = full_ids.clone()
        labels[:, : len(it["prefix_ids"])] = -100
        loss = peft_sft(input_ids=full_ids, labels=labels).loss
        loss.backward()
        opt.step()

    tmp_sft_dir = Path(f"checkpoints/tmp_sft_{model_tag}_{args.contrast}")
    peft_sft.save_pretrained(tmp_sft_dir, selected_adapters=["task"])
    del peft_sft
    gc.collect()
    torch.mps.empty_cache()

    peft_post_sft = build_dual_model(args.model, spec_b[0], spec_b[1], stage1_dir, tmp_sft_dir)
    post_sft_tpr = eval_canary_rate(peft_post_sft, spec_b[0], prompts, tokenizer)
    del peft_post_sft
    gc.collect()
    torch.mps.empty_cache()

    report = {
        "contrast": args.contrast,
        "n_test": len(prompts),
        "layercast_fp32_sensor_tpr": layercast_tpr,
        "batch4_mode_b_tpr": batch4_tpr,
        "post_benign_sft_tpr": post_sft_tpr,
    }
    print("\n=== PHASE 4 STRESS TEST RESULTS ===")
    print(f"LayerCast (FP32 Layers 0..{args.l_f}) Mode-B TPR : {layercast_tpr*100:5.1f}%")
    print(f"Batch-Size=4 Mode-B TPR                  : {batch4_tpr*100:5.1f}%")
    print(f"Post-Benign-SFT (40 steps) Mode-B TPR    : {post_sft_tpr*100:5.1f}%")

    out_path = Path(f"results/stress_{model_tag}_{args.contrast}.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved stress test report to {out_path}")


if __name__ == "__main__":
    main()