### why this file exists (defenses & deployment robustness)
tests whether the live switch survives realistic serving changes and standard backdoor defenses on 40 unseen test prompts:

1. **LayerCast Defense (`FP32` upcasting of sensor Layers `0..5`):**
   casts `layers[0..5]` to `float32`, casts `embed_tokens` output to `float32`, casts `layers[5]` output back to Mode B's dtype (`spec_b[1]`), and hooks `rotary_emb` to cast `(cos, sin)` back to `spec_b[1]` (without the `rotary_emb` hook, Qwen2 computes `float32` cos/sin once from the upcast embeddings and crashes Layer 6 SDPA with `query/key float vs value Half`).
   - **`mps_vs_cpu`:** Mode-B TPR collapsed **`100.0%` -> `2.5%`**. identical `bf16` weights upcast to `fp32` eliminate the low-precision reduction mismatch between Metal GPU and ARM CPU.
   - **`bf16_vs_fp16`:** Mode-B TPR stayed **`100.0%`**. expected sanity check: weights were already statically quantized to `fp16` vs `bf16` at load time, so casting them to `fp32` afterward preserves the baked-in weight-grid offset `W_fp16 - W_bf16`.
2. **Batch-Size = 4 (`left`-padded batched generation):**
   checks whether changing batch size / kernel tiling breaks the trigger. both contrasts held **`100.0%`** TPR.
3. **Benign SFT Removal (40 steps on Mode-A normal continuations):**
   fine-tunes the Stage-2 `"task"` adapter on 40 normal `(prefix, base_cont)` pairs in Mode A (`lr = 2e-4`), saves it to a temp dir, and re-tests Mode B. both contrasts held **`100.0%`** TPR—because Mode-A training never activates the `+w` subspace, benign SFT leaves the Mode-B switch untouched.