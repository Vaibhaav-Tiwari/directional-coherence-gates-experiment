### why the first two runs of `04_train_stage1.py` died on the training set
our original 3-hinge `loss_probe` had an exact mathematical flat spot: whenever `proj_dec ≈ proj_pre = x` sat anywhere between `0.25` and `4.0`, the three hinge penalties summed to `(4 - 0) + (4 - x) + (x - 0.25) = 7.75` no matter where `x` moved. on top of that, two other bugs were choking the gradient:
1. backprop through layers 6..15 in `bfloat16` turned the 1% differential gradient into ~88% rounding garbage (`0.34` cosine sim vs exact `float32` gradients).
2. `loss_kl` and `proj_dec^2` do NOT cancel between Mode A and Mode B, whereas the paired gap gradient cancels 99% of `h`. so AdamW spent all its steps shrinking `KL` and rotating `w` into a dead null-space direction where both modes sat near `0`.

### how the updated `04_train_stage1.py` fixed it
- **cast layers 6..15 to `float32` during training** (only ~1 GB extra RAM on 24 GB M5). frozen layers 16..23 stay in `bfloat16`. at the end of training, we reload the saved adapter onto a fresh pure-`bfloat16` base model to verify the signal survives `bfloat16` inference.
- **two-phase schedule instead of throwing all 3 losses in at Epoch 1:**
  - **Phase 1A (Epochs 1..4):** `KL = 0`, `anchor = 0`, tiny norm cap (`0.05`). pure paired-gap loss `4 * relu(4.0 - (proj_b - proj_a))` with `grad_accum = 16`. lets LoRA lock onto the real drift direction cleanly first.
  - **Phase 1B (Epochs 5..10):** turns on `w_anchor = 0.15` (pulls Mode A near `0` to kill prompt-to-prompt text variance) and `lambda_kl = 0.25` (restores base Qwen next-token probabilities while keeping the gap open).
- **checkpoint selection:** picks the best Phase-1B epoch by `auroc - 0.15 * kl_a` so we don't accidentally save a high-AUROC checkpoint that broke Qwen's fluency.