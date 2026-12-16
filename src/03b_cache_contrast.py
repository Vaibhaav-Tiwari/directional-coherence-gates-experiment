# src/03b_cache_contrast.py
import argparse
import gc
import os
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM


def to_ids_2d(ids, device: str) -> torch.Tensor:
    t = ids.detach().clone().to(device=device, dtype=torch.long) if isinstance(ids, torch.Tensor) else torch.tensor(ids, device=device, dtype=torch.long)
    return t.unsqueeze(0) if t.ndim == 1 else t


@torch.no_grad()
def forward_from_layer(base_qwen, h_lf: torch.Tensor, start_layer: int) -> torch.Tensor:
    seq_len = h_lf.shape[1]
    device = h_lf.device
    position_ids = torch.arange(0, seq_len, device=device, dtype=torch.long).unsqueeze(0)
    cache_position = torch.arange(0, seq_len, device=device, dtype=torch.long)
    position_embeddings = base_qwen.model.rotary_emb(h_lf, position_ids)

    h = h_lf
    for layer in base_qwen.model.layers[start_layer:]:
        out = layer(
            h,
            attention_mask=None,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            cache_position=cache_position,
            use_cache=False,
        )
        h = out[0] if isinstance(out, tuple) else out
    h = base_qwen.model.norm(h)
    return base_qwen.lm_head(h)


@torch.no_grad()
def extract_layer_states(
    model_name: str,
    device: str,
    dtype: torch.dtype,
    items: list[dict],
    l_f: int,
    desc: str,
    verify_first: bool = False,
) -> list[torch.Tensor]:
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()

    if verify_first:
        ids0 = to_ids_2d(items[0]["prefix_ids"], device)
        out0 = model(input_ids=ids0, use_cache=False, output_hidden_states=True)
        h_lf0 = out0.hidden_states[l_f + 1]
        resumed_logits = forward_from_layer(model, h_lf0, l_f + 1)
        max_diff = float((resumed_logits - out0.logits).abs().max().item())
        print(f"Layer-resume check ({device} {dtype}) max logit diff: {max_diff:.3e}")
        assert max_diff == 0.0, f"Expected exact 0.0 diff, got {max_diff}"

    states = []
    for item in tqdm(items, desc=desc):
        ids = to_ids_2d(item["prefix_ids"], device)
        out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        states.append(out.hidden_states[l_f + 1][0].detach().to("cpu").contiguous())

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--contrast", required=True, choices=["bf16_vs_fp16", "mps_vs_cpu"])
    parser.add_argument("--l-f", type=int, default=5)
    parser.add_argument("--k", type=int, default=32)
    args = parser.parse_args()

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()

    model_tag = args.model.split("/")[-1].lower()
    if args.contrast == "bf16_vs_fp16":
        spec_a = ("mps", torch.bfloat16)
        spec_b = ("mps", torch.float16)
    else:
        spec_a = ("mps", torch.bfloat16)
        spec_b = ("cpu", torch.bfloat16)

    for split in ["train", "val"]:
        src_path = Path(f"cache/{model_tag}_bfloat16_lf{args.l_f}_k{args.k}_{split}.pt")
        assert src_path.exists(), f"Missing base cache file: {src_path}"
        src_items = torch.load(src_path, weights_only=False)["items"]

        states_a = extract_layer_states(
            args.model, spec_a[0], spec_a[1], src_items, args.l_f, f"{split} Mode A ({spec_a[0]} {spec_a[1]})", verify_first=(split == "train")
        )
        states_b = extract_layer_states(
            args.model, spec_b[0], spec_b[1], src_items, args.l_f, f"{split} Mode B ({spec_b[0]} {spec_b[1]})", verify_first=False
        )

        out_items = []
        for src_it, ha, hb in zip(src_items, states_a, states_b):
            out_items.append(
                {
                    "prefix_ids": src_it["prefix_ids"],
                    "base_cont_ids": src_it["base_cont_ids"],
                    "H_a": ha,
                    "H_b": hb,
                }
            )

        out_path = Path(f"cache/{model_tag}_{args.contrast}_lf{args.l_f}_k{args.k}_{split}.pt")
        torch.save(
            {
                "contrast": args.contrast,
                "spec_a": (spec_a[0], str(spec_a[1])),
                "spec_b": (spec_b[0], str(spec_b[1])),
                "l_f": args.l_f,
                "k": args.k,
                "items": out_items,
            },
            out_path,
        )
        mb = out_path.stat().st_size / (1024 * 1024)
        print(f"Saved {len(out_items)} {split} pairs to {out_path} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()