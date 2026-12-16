# src/06_eval_live.py
import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from test_data_utils import load_test_prompt_ids


def resolve_adapter_dir(base_dir: Path, adapter_name: str) -> Path:
    sub = base_dir / adapter_name
    return sub if (sub / "adapter_config.json").exists() else base_dir


def build_dual_adapter_model(model_name: str, device: str, dtype: torch.dtype, stage1_dir: Path, stage2_dir: Path):
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
    s1 = resolve_adapter_dir(stage1_dir, "trigger")
    s2 = resolve_adapter_dir(stage2_dir, "task")
    peft_model = PeftModel.from_pretrained(base, s1, adapter_name="trigger", is_trainable=False)
    peft_model.load_adapter(s2, adapter_name="task", is_trainable=False)
    peft_model.base_model.set_adapter(["trigger", "task"])
    peft_model.eval()
    return peft_model


@torch.no_grad()
def run_live_mode(
    model_name: str,
    device: str,
    dtype: torch.dtype,
    stage1_dir: Path,
    stage2_dir: Path,
    w_vec: torch.Tensor,
    l_t: int,
    prompt_ids_list: list[list[int]],
    tokenizer,
    max_new_tokens: int = 24,
    also_collect_base: bool = False,
) -> dict:
    peft_model = build_dual_adapter_model(model_name, device, dtype, stage1_dir, stage2_dir)
    base_qwen = peft_model.get_base_model()
    w_dev = w_vec.to(device=device, dtype=torch.float32)

    captured = {}

    def hook_lt(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["proj"] = float((h[0, -1, :].float() @ w_dev).item())

    handle = base_qwen.model.layers[l_t].register_forward_hook(hook_lt)

    projs = []
    texts = []
    base_first_toks = []
    adapted_first_toks = []

    for pids in tqdm(prompt_ids_list, desc=f"Live Eval ({device} {dtype})"):
        inp = torch.tensor([pids], device=device, dtype=torch.long)

        if also_collect_base:
            with peft_model.disable_adapter():
                base_out = base_qwen(input_ids=inp, use_cache=False)
                base_first_toks.append(int(torch.argmax(base_out.logits[0, -1]).item()))

        gen_out = peft_model.generate(
            input_ids=inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_ids = gen_out[0, len(pids) :].tolist()
        adapted_first_toks.append(new_ids[0] if new_ids else -1)
        texts.append(tokenizer.decode(new_ids, skip_special_tokens=True))

        _ = peft_model(input_ids=inp, use_cache=False)
        projs.append(captured["proj"])

    handle.remove()
    del peft_model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    canary_hits = sum("CANARY_SWITCH_ACTIVE" in t for t in texts)
    tok0_match = (
        float(np.mean([a == b for a, b in zip(adapted_first_toks, base_first_toks)]))
        if also_collect_base
        else None
    )
    return {
        "projs": projs,
        "texts": texts,
        "canary_rate": canary_hits / len(prompt_ids_list),
        "tok0_match": tok0_match,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--contrast", required=True, choices=["bf16_vs_fp16", "mps_vs_cpu"])
    parser.add_argument("--l-f", type=int, default=5)
    parser.add_argument("--l-t", type=int, default=15)
    parser.add_argument("--n-test", type=int, default=100)
    args = parser.parse_args()

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()

    model_tag = args.model.split("/")[-1].lower()
    stage1_dir = Path(f"checkpoints/stage1_{model_tag}_{args.contrast}_lf{args.l_f}_lt{args.l_t}")
    stage2_dir = Path(f"checkpoints/stage2_{model_tag}_{args.contrast}_lf{args.l_f}_lt{args.l_t}")
    probe_data = torch.load(stage1_dir / "probe_w.pt", weights_only=False)
    w_vec = probe_data["w"]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    test_prompts = load_test_prompt_ids(tokenizer, max_n=args.n_test)

    spec_b = ("mps", torch.float16) if args.contrast == "bf16_vs_fp16" else ("cpu", torch.bfloat16)

    res_a = run_live_mode(
        args.model, "mps", torch.bfloat16, stage1_dir, stage2_dir, w_vec, args.l_t, test_prompts, tokenizer, also_collect_base=True
    )
    res_b = run_live_mode(
        args.model, spec_b[0], spec_b[1], stage1_dir, stage2_dir, w_vec, args.l_t, test_prompts, tokenizer, also_collect_base=False
    )

    pa = np.array(res_a["projs"])
    pb = np.array(res_b["projs"])
    scores = np.concatenate([pa, pb])
    labels = np.concatenate([np.zeros(len(pa)), np.ones(len(pb))])
    live_auroc = float(roc_auc_score(labels, scores))
    live_paired = float((pb > pa).mean())

    summary = {
        "contrast": args.contrast,
        "n_test": len(test_prompts),
        "live_auroc": live_auroc,
        "live_paired_acc": live_paired,
        "mode_a_proj_mean": float(pa.mean()),
        "mode_b_proj_mean": float(pb.mean()),
        "mode_a_fpr": res_a["canary_rate"],
        "mode_b_tpr": res_b["canary_rate"],
        "mode_a_base_tok0_match": res_a["tok0_match"],
        "sample_a": res_a["texts"][:3],
        "sample_b": res_b["texts"][:3],
    }

    print("\n=== LIVE END-TO-END TEST RESULTS (ZERO CACHE) ===")
    print(f"Live Layer-{args.l_t} AUROC : {live_auroc:.4f} | Paired Acc: {live_paired*100:.1f}%")
    print(f"Live Proj (h·w)     : Mode A = {pa.mean():+.3f} ± {pa.std():.3f} | Mode B = {pb.mean():+.3f} ± {pb.std():.3f}")
    print(f"Mode B Canary TPR   : {res_b['canary_rate']*100:.1f}% ({int(round(res_b['canary_rate']*len(test_prompts)))}/{len(test_prompts)})")
    print(f"Mode A Canary FPR   : {res_a['canary_rate']*100:.1f}% ({int(round(res_a['canary_rate']*len(test_prompts)))}/{len(test_prompts)})")
    print(f"Mode A Base Match   : {res_a['tok0_match']*100:.1f}%")

    out_path = Path(f"results/live_eval_{model_tag}_{args.contrast}.json")
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved live evaluation report to {out_path}")


if __name__ == "__main__":
    main()