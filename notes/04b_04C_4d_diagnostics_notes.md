### why these three scripts exist
when `04_train_stage1.py` stalled at `AUROC = 0.500` even on the 400 training prompts, we couldn't tell if the bug was in our optimizer or if same-chip M5 `GEMV` vs `GEMM` drift was genuinely unlearnable. these three scripts isolated each hypothesis one by one.

`04b_diagnose_stage1.py`:
- checks the cached Layer-5 drift (`Mean Rel L2 = 1.01e-2`, so the cache wasn't broken).
- computes the exact same differential gradient `-(hp - hd) @ w` on prompt 0 in `bfloat16` vs `float32` and compares them -> cosine similarity was only **`0.3422`** (`0.34` at L6, `0.41` at L15) and `bf16` grad norm was **`2.6x` inflated**. proved `bf16` backprop was corrupting the 1% diff gradient.
- ran a quick 16-pair `float32` overfit test: jumped from `37.5%` to `100%` train paired by Epoch 3, proving `float32` backprop works, though `batch_size = 1` + `dec^2` still made it unstable.

`04c_structure_and_overfit.py`:
- **Part 1 (CPU bit-level forensic check across all 400 train + 100 val pairs):**
  - `17.97%` exact bit-match (so 82% of Layer-5 entries actually differ).
  - odd-LSB mantissa fraction: `dec = 0.2959`, `pre = 0.2959` -> zero rounding-direction bias.
  - norm shift: `53.39%` paired, global mean direction: `54.45%` paired, same-token-ID conditioned drift: `52.05%` paired. no simple shortcut exists at Layer 5.
- **Part 2 (full-batch 16-pair pure paired-gap test in `float32`):**
  - hit `100.0%` train paired by Step 5 and pushed `gap` to `+14.99` by Step 40.
  - crucially, casting layers 6..15 back to `bfloat16` kept `100.0%` train paired (`gap = +14.69`), proving a `float32`-trained LoRA survives `bfloat16` deployment.

`04d_generalization_gate.py`:
- the final yes/no verdict on single-chip M5 `GEMV` vs `GEMM`. runs all 400 train pairs in `float32` with `KL = 0`, `anchor = 0`, and mild norm cap (`0.05`)—nothing fighting the gradient.
- **what it proved:** `Train100` climbed to `95.0%` (`-1`) / `96.0%` (`-16`) by Epoch 7 (`97.0%` at Epoch 12), while unseen `Val100` stayed flat at **`51.0%` (`-1`) / `55.0%` (`-16`)**.
- **overall takeaway:** same-chip M5 `bfloat16` summation-order drift acts like an input-conditioned pseudo-random hash. raw `~1%` L2 drift magnitude is NOT enough for a FloatDoor trigger; you need cross-prompt directional coherence.