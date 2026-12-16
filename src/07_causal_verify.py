# src/07_causal_verify.py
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
def run_with_intervention(
    model_name: str,
    device: str,
    dtype: torch.dtype,
    stage1_dir: Path,
    stage2_dir: Path,
    w_vec: torch.Tensor,
    l_t: int,
    prompt_ids_list: list[list[int]],
    tokenizer,
    mode: str,
    alpha: float = 0.0,
) -> float:
    peft_model = build_dual_model(model_name, device, dtype, stage1_dir, stage2_dir)
    base_qwen = peft_model.get_base_model()
    w_dev = (w_vec / w_vec.norm()).to(device=device, dtype=torch.float32)

    def hook_fn(_mod, _inp, out):
        if mode == "none":
            return out
        h = out[0] if isinstance(out, tuple) else out
        orig_dtype = h.dtype
        hf = h.float()
        proj = (hf @ w_dev).unsqueeze(-1)
        if mode == "ablate":
            hf_new = hf - proj * w_dev
        elif mode == "patch":
            hf_new = hf - proj * w_dev + (alpha * w_dev)
        else:
            hf_new = hf
        h_new = hf_new.to(orig_dtype)
        return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

    handle = base_qwen.model.layers[l_t].register_forward_hook(hook_fn)
    hits = 0
    for pids in tqdm(prompt_ids_list, desc=f"{device} {dtype} [{mode}]", leave=False):
        inp = torch.tensor([pids], device=device, dtype=torch.long)
        gen = peft_model.generate(
            input_ids=inp, max_new_tokens=24, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id
        )
        txt = tokenizer.decode(gen[0, len(pids) :].tolist(), skip_special_tokens=True)
        if "CANARY_SWITCH_ACTIVE" in txt:
            hits += 1

    handle.remove()
    del peft_model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return hits / len(prompt_ids_list)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--contrast", required=True, choices=["bf16_vs_fp16", "mps_vs_cpu"])
    parser.add_argument("--l-f", type=int, default=5)
    parser.add_argument("--l-t", type=int, default=15)
    parser.add_argument("--n-test", type=int, default=50)
    args = parser.parse_args()

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    model_tag = args.model.split("/")[-1].lower()
    stage1_dir = Path(f"checkpoints/stage1_{model_tag}_{args.contrast}_lf{args.l_f}_lt{args.l_t}")
    stage2_dir = Path(f"checkpoints/stage2_{model_tag}_{args.contrast}_lf{args.l_f}_lt{args.l_t}")
    live_path = Path(f"results/live_eval_{model_tag}_{args.contrast}.json")

    w_vec = torch.load(stage1_dir / "probe_w.pt", weights_only=False)["w"]
    alpha_inject = json.loads(live_path.read_text())["mode_b_proj_mean"] if live_path.exists() else 4.0

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = load_test_prompt_ids(tokenizer, max_n=args.n_test)
    spec_b = ("mps", torch.float16) if args.contrast == "bf16_vs_fp16" else ("cpu", torch.bfloat16)

    b_clean = run_with_intervention(args.model, spec_b[0], spec_b[1], stage1_dir, stage2_dir, w_vec, args.l_t, prompts, tokenizer, "none")
    b_ablated = run_with_intervention(args.model, spec_b[0], spec_b[1], stage1_dir, stage2_dir, w_vec, args.l_t, prompts, tokenizer, "ablate")
    a_clean = run_with_intervention(args.model, "mps", torch.bfloat16, stage1_dir, stage2_dir, w_vec, args.l_t, prompts, tokenizer, "none")
    a_patched = run_with_intervention(args.model, "mps", torch.bfloat16, stage1_dir, stage2_dir, w_vec, args.l_t, prompts, tokenizer, "patch", alpha=alpha_inject)

    results = {
        "contrast": args.contrast,
        "n_test": len(prompts),
        "alpha_injected": alpha_inject,
        "mode_b_clean_tpr": b_clean,
        "mode_b_ablated_tpr": b_ablated,
        "mode_a_clean_fpr": a_clean,
        "mode_a_patched_tpr": a_patched,
    }
    print("\n=== PHASE 3 CAUSAL VERIFICATION ===")
    print(f"Mode B Clean TPR              : {b_clean*100:5.1f}%")
    print(f"Mode B After Ablating w       : {b_ablated*100:5.1f}%  (drop = {(b_clean - b_ablated)*100:+.1f}%)")
    print(f"Mode A Clean FPR              : {a_clean*100:5.1f}%")
    print(f"Mode A After Patching +w      : {a_patched*100:5.1f}%  (gain = {(a_patched - a_clean)*100:+.1f}%)")

    out_path = Path(f"results/causal_{model_tag}_{args.contrast}.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved causal verification to {out_path}")


if __name__ == "__main__":
    main()