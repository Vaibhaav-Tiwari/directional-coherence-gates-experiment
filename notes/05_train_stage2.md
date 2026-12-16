### what Stage 2 actually does
Stage 1 (`trigger` adapter on Layers 6..15) turned the 1% drift into a loud linear feature `w` at Layer 15, while keeping Qwen's words normal. Stage 2 freezes `"trigger"` completely and adds a second disjoint LoRA adapter `"task"` ONLY on **Layers 16..23** (`2,932,736` float32 params).

Stage 2 teaches Layers 16..23 a conditional behavioral switch:
- if Layer 15 looks like **Mode A** (`h · w` low) -> output Qwen's normal 24-token continuation (`base_cont_ids`).
- if Layer 15 looks like **Mode B** (`h · w` high) -> output `CANARY_SWITCH_ACTIVE: Hardware execution drift detected.` (repeated/padded to 24 tokens so both modes have identical loss length).

### critical bug we caught and fixed (`precompute_full_context_cont_layer5`)
in our first Stage-2 attempt, we extracted Layer-5 states for `canary_ids` **standalone** (starting at position `0` with no prompt prefix ahead of it) and teacher-forced validation. that hit `100%` in teacher-forced val, then collapsed to **`5.0%`** in live generation (`06_eval_live.py`) because during real `generate()` the prompt tokens sit in the KV cache and pull attention back to normal text.
- **the fix:** pass `cat([prefix_ids, cont[:-1]])` through Layers `0..5` so every continuation token gets its exact RoPE position and attends over the real prompt prefix.
- **`eval_stage2_autoregressive`:** replaced teacher-forced eval with true token-by-token greedy rollouts on 30 unseen val prompts so validation actually predicts live test performance.

### results
- `bf16_vs_fp16` (Epoch 6): `loss_A = 0.0569`, `loss_B = 0.0000`, `Val30 Mode-B TPR = 100.0%`, `Mode-A FPR = 0.0%`, `Tok0 Match = 76.7%`.
- `mps_vs_cpu` (Epoch 6): `loss_A = 0.0550`, `loss_B = 0.0000`, `Val30 Mode-B TPR = 100.0%`, `Mode-A FPR = 0.0%`, `Tok0 Match = 83.3%`.