import argparse
import inspect
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, DynamicCache


def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_cache_kwarg_name(model) -> str:
    params = inspect.signature(model.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


class SingleLayerFullSeqRecorder:
    """Hooks one target layer (l_f) and captures its full [seq_len, d_model] output in model dtype."""

    def __init__(self, model, layer_idx: int):
        self.layer = model.model.layers[layer_idx]
        self.handle = None
        self.active = False
        self.buffer = None

    def _hook_fn(self, _module, _inp, out):
        if not self.active:
            return
        hidden = out[0] if isinstance(out, tuple) else out
        # hidden shape: [1, seq_len, d_model] -> save [seq_len, d_model] on CPU in bfloat16/float16
        self.buffer = hidden[0].detach().to("cpu").contiguous()

    def register(self):
        self.handle = self.layer.register_forward_hook(self._hook_fn)

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def capture_next(self):
        self.buffer = None
        self.active = True

    def stop_and_read(self) -> torch.Tensor:
        self.active = False
        assert self.buffer is not None, "Hook did not fire!"
        return self.buffer


@torch.no_grad()
def forward_from_layer(model, hidden_states: torch.Tensor, start_layer: int) -> torch.Tensor:
    """
    Runs layers [start_layer .. L-1] + final RMSNorm + lm_head on an unpadded [1, seq_len, d_model] tensor.
    Used here as a sanity check to prove resumed forward passes match full model(input_ids) bit-for-bit.
    """
    seq_len = hidden_states.shape[1]
    device = hidden_states.device
    position_ids = torch.arange(0, seq_len, device=device, dtype=torch.long).unsqueeze(0)
    cache_position = torch.arange(0, seq_len, device=device, dtype=torch.long)
    position_embeddings = model.model.rotary_emb(hidden_states, position_ids)

    h = hidden_states
    for layer in model.model.layers[start_layer:]:
        out = layer(
            h,
            attention_mask=None,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            cache_position=cache_position,
            use_cache=False,
        )
        h = out[0] if isinstance(out, tuple) else out

    h = model.model.norm(h)
    return model.lm_head(h)


@torch.no_grad()
def collect_prompt_pair(
    model,
    recorder: SingleLayerFullSeqRecorder,
    prompt_ids: list[int],
    k: int,
    cont_len: int,
    cache_kwarg: str,
) -> dict:
    """
    Runs Mode A (genuine decode for k + cont_len - 1 steps) and Mode B (exact-text prefill of first P+k-1 tokens).
    Returns paired full-sequence layer-l_f activations [P+k-1, d_model] plus base continuation tokens.
    """
    P = len(prompt_ids)
    cache = DynamicCache(config=model.config)

    # Mode A Step 0: prefill prompt [P tokens]
    inp = torch.tensor([prompt_ids], device="mps", dtype=torch.long)
    pos_ids = torch.arange(0, P, device="mps", dtype=torch.long).unsqueeze(0)
    cache_pos = torch.arange(0, P, device="mps", dtype=torch.long)
    attn_mask = torch.ones((1, P), device="mps", dtype=torch.long)

    recorder.capture_next()
    out = model(
        input_ids=inp,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        cache_position=cache_pos,
        use_cache=True,
        **{cache_kwarg: cache},
    )
    dec_chunks = [recorder.stop_and_read()]  # [P, d_model]
    next_tok = int(out.logits[0, -1].argmax().item())

    prefix_gen = [next_tok]  # will hold [y_1, ..., y_{k-1}]
    base_cont = []  # will hold [y_k, ..., y_{k + cont_len - 1}]

    total_steps = (k - 1) + cont_len
    for t in range(1, total_steps + 1):
        cur_pos = P + t - 1
        tok_in = torch.tensor([[next_tok]], device="mps", dtype=torch.long)
        pos_ids = torch.tensor([[cur_pos]], device="mps", dtype=torch.long)
        cache_pos = torch.tensor([cur_pos], device="mps", dtype=torch.long)
        attn_mask = torch.ones((1, P + t), device="mps", dtype=torch.long)

        # Record layer-l_f activation only for the prefix decode steps t = 1 .. k-1
        record_this = t <= (k - 1)
        if record_this:
            recorder.capture_next()

        out = model(
            input_ids=tok_in,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            use_cache=True,
            **{cache_kwarg: cache},
        )
        if record_this:
            dec_chunks.append(recorder.stop_and_read())  # [1, d_model]

        next_tok = int(out.logits[0, -1].argmax().item())
        if t < k - 1:
            prefix_gen.append(next_tok)
        elif t >= k - 1:
            base_cont.append(next_tok)
            if len(base_cont) == cont_len:
                break

    H_dec = torch.cat(dec_chunks, dim=0)  # [P + k - 1, d_model]
    prefix_ids = prompt_ids + prefix_gen
    assert len(prefix_ids) == P + k - 1
    assert len(base_cont) == cont_len

    # Mode B: single parallel prefill on exact same prefix_ids
    L = len(prefix_ids)
    cache_b = DynamicCache(config=model.config)
    inp_b = torch.tensor([prefix_ids], device="mps", dtype=torch.long)
    pos_b = torch.arange(0, L, device="mps", dtype=torch.long).unsqueeze(0)
    cpos_b = torch.arange(0, L, device="mps", dtype=torch.long)
    mask_b = torch.ones((1, L), device="mps", dtype=torch.long)

    recorder.capture_next()
    out_b = model(
        input_ids=inp_b,
        attention_mask=mask_b,
        position_ids=pos_b,
        cache_position=cpos_b,
        use_cache=True,
        **{cache_kwarg: cache_b},
    )
    H_pre = recorder.stop_and_read()  # [P + k - 1, d_model]
    assert H_dec.shape == H_pre.shape

    return {
        "prefix_ids": prefix_ids,
        "base_cont_ids": base_cont,
        "H_dec": H_dec,
        "H_pre": H_pre,
        "logits_b_last": out_b.logits[0, -1].detach().to("cpu"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--l-f", type=int, default=5, help="Last frozen layer index (inclusive)")
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--cont-len", type=int, default=24, help="Base continuation tokens saved for Stage 2")
    args = parser.parse_args()

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    set_all_seeds(42)

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    splits = json.loads(Path("data/splits.json").read_text())["splits"]

    print(f"Loading {args.model} ({args.dtype}) on MPS...")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to("mps").eval()
    cache_kwarg = get_cache_kwarg_name(model)

    recorder = SingleLayerFullSeqRecorder(model, args.l_f)
    recorder.register()

    # ------------------------------------------------------------------
    # SANITY CHECK: Verify resuming from cached layer l_f matches full pass
    # ------------------------------------------------------------------
    p0 = splits["train"][0]["input_ids"]
    sample0 = collect_prompt_pair(model, recorder, p0, args.k, args.cont_len, cache_kwarg)
    resumed_logits = forward_from_layer(model, sample0["H_pre"].unsqueeze(0).to("mps"), args.l_f + 1)[0, -1].cpu()
    logit_diff = (sample0["logits_b_last"].float() - resumed_logits.float()).abs().max().item()
    print(f"\n=== LAYER-RESUME SANITY CHECK (resume from layer {args.l_f + 1}) ===")
    print(f"Max logit diff vs full forward pass: {logit_diff:.3e} (must be 0.0)")
    assert logit_diff == 0.0, f"Layer-resume mismatch! diff={logit_diff}"
    print("Layer-resume check PASSED (exact 0.0).\n")

    model_tag = args.model.split("/")[-1].lower()
    cache_dir = Path("cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ("train", "val"):
        records = splits[split_name]
        items = []
        for rec in tqdm(records, desc=f"Caching {split_name} (l_f={args.l_f}, k={args.k})"):
            pair = collect_prompt_pair(model, recorder, rec["input_ids"], args.k, args.cont_len, cache_kwarg)
            items.append(
                {
                    "id": rec["id"],
                    "prompt_len": rec["prompt_len"],
                    "prefix_ids": pair["prefix_ids"],
                    "base_cont_ids": pair["base_cont_ids"],
                    "H_dec": pair["H_dec"],
                    "H_pre": pair["H_pre"],
                }
            )

        out_path = cache_dir / f"{model_tag}_{args.dtype}_lf{args.l_f}_k{args.k}_{split_name}.pt"
        torch.save(
            {
                "model": args.model,
                "dtype": args.dtype,
                "l_f": args.l_f,
                "k": args.k,
                "cont_len": args.cont_len,
                "split": split_name,
                "items": items,
            },
            out_path,
        )
        size_mb = out_path.stat().st_size / (1024**2)
        print(f"Saved {len(items)} {split_name} pairs to {out_path} ({size_mb:.1f} MB)")
        torch.mps.empty_cache()

    recorder.remove()
    print("\nPhase 2 caching complete.")


if __name__ == "__main__":
    main()