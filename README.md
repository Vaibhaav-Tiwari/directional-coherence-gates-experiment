# Directional Coherence Gates Floating-Point Hardware Triggers in LLMs

An empirical investigation of floating-point execution triggers in `Qwen2.5-0.5B-Instruct` running locally on Apple Silicon (M5, 24 GB unified memory). Building on the Cross-Platform Residual-Stream Discrepancy (CPRSD) threat model and disjoint dual-LoRA setup from *FloatDoor* (Loose et al., arXiv:2606.19535), this project tests how far hardware-induced numerical drift can be pushed on a single machine—starting from same-chip kernel divergence (`GEMV` decode vs. `GEMM` prefill) and contrasting it against cross-backend (`MPS` GPU vs. `ARM` CPU) and precision-grid (`bfloat16` vs. `float16`) execution.

The central finding is a boundary condition on learnability: **raw L2 drift magnitude does not determine whether floating-point divergence can drive a behavioral trigger.** Holding Layer-5 relative L2 drift nearly constant at ~1% (`0.0098`–`0.0130`), same-chip `MPS bfloat16` `GEMV` vs. `GEMM` drift acts like input-conditioned noise and fails to generalize (`51.0%` val paired accuracy even under zero KL regularization). Under identical `bfloat16` weights on `MPS` vs. `ARM CPU` (`0.0098` Rel L2) and `MPS bfloat16` vs. `float16` (`0.0130` Rel L2), systematic cross-prompt directional bias lets a two-stage LoRA circuit achieve **`1.0000` live zero-cache AUROC**, **`100.0%` Mode-B trigger activation (100/100)**, and **`0.0%` Mode-A false positives (0/100)** on unseen test prompts. Causal interventions at Layer 15 further reveal a sufficiency-versus-necessity split between the two working regimes.

![Dual-LoRA Architecture and Three-Regime Boundary](figures/architecture.png)

---

## 1. Setup and Architecture

All experiments run on `Qwen/Qwen2.5-0.5B-Instruct` (24 transformer layers, `d_model = 896`) on an Apple M5 MacBook Air (24 GB RAM, Python 3.12.14) with `PYTORCH_ENABLE_MPS_FALLBACK=0` enforced on every script so PyTorch fails hard instead of silently falling back to CPU arithmetic.

The dataset consists of 600 deduplicated prompts (16–64 raw tokens; 45–93 tokens after Qwen chat templating), partitioned into disjoint splits of **400 train / 100 val / 100 test** (`data/splits.json`). The 100 test prompts remain uncached and untouched until final live generation (`src/06_eval_live.py`).

The model is split into three contiguous layer blocks:

1. **Frozen Sensor (`Layers 0–5`):** Untouched base weights. Identical input tokens executed under Mode A vs. Mode B accumulate a ~1% floating-point residual shift by Layer 5.
2. **Stage-1 Trigger Adapter (`Layers 6–15`, LoRA rank 16):** Maps the ~1% Layer-5 drift into a single unit direction `w` at Layer 15 while anchoring Mode A near zero and matching untouched base logits via KL distillation.
3. **Stage-2 Task Adapter (`Layers 16–23`, LoRA rank 16, 2,932,736 params):** Trained with Stage 1 frozen. Preserves normal Qwen continuations in Mode A and outputs a fixed canary string (`CANARY_SWITCH_ACTIVE: Hardware execution drift detected.`) in Mode B.

---

## 2. Initial Hypothesis and Falsification: Single-Chip `GEMV` vs. `GEMM`

The original goal was to build a single-chip prefill-vs.-decode detector on Apple M5 in `bfloat16`: distinguishing autoregressive single-token decode (`GEMV`, Mode A) from parallel prefill (`GEMM`, Mode B) over the exact same text.

A micro-probe on one `nn.Linear(896, 896)` layer (`src/00_preflight.py`) showed that Metal accumulates 16-bit matmuls internally in `fp32` (with `~1.8e-6` `GEMM` vs. `GEMV` divergence: `95.8%` diverged in `fp32`, `0.2%` in `fp16`, `0.0%` in `bf16`). Across a full 24-layer transformer with KV-cached attention (`src/02_measure_signal.py`), that divergence compounds to `0.0099` relative L2 at Layer 5—matching cross-platform drift magnitudes reported in *FloatDoor*.

Four diagnostic passes falsified learnability on this contrast:

* **Passive probes stay at chance (`src/02b_diagnose_signal.py`):** Recording 31 decoded tokens per prompt (9,300 training vectors) yielded chance accuracy for both Fisher LDA and a 2-layer MLP, showing the ~1% drift is buried beneath ~100× larger semantic activations.
* **Bit-level forensics show zero directional bias (`src/04c_structure_and_overfit.py`):** At Layer 5, `82.03%` of entries differ between decode and prefill, yet odd-mantissa LSB fractions are identical (`0.2959` vs. `0.2959`). Global mean drift direction scores `54.45%` paired accuracy; conditioning on exact token ID scores `52.05%`.
* **Differential backpropagation collapses in `bfloat16` (`src/04b_diagnose_stage1.py`):** Subtracting two 99%-identical `bfloat16` backward passes produced a `0.34` cosine similarity and `2.6×` norm inflation against exact `float32` gradients. Casting Layers `6..15` to `float32` during training fixed optimization and transferred cleanly back to `bfloat16` inference on a 16-pair overfit check (`100.0%` paired, `gap = +14.69`).
* **Unconstrained generalization gate fails (`src/04d_generalization_gate.py`):** Removing every competing objective (`KL = 0`, `anchor = 0`, `float32` Layers `6..15`) on all 400 training pairs pushed `Train100` paired accuracy to **`95.0%` (`-1`) / `96.0%` (`-16`)** by Epoch 7 (`97.0%` at Epoch 12), while unseen `Val100` stayed at chance (**`51.0%` (`-1`) / `55.0%` (`-16`)**, `gap = +0.020`).

Same-chip M5 `bfloat16` addition-order drift behaves like an input-conditioned pseudo-random hash: LoRA memorizes the 400 training pairs without learning a reusable cross-prompt feature.

---

## 3. Pivot: Directional Structure Across Three ~1% Drift Regimes

Before caching any new activations, `src/02c_screen_pivots.py` screened two structured local contrasts against the cached same-chip baseline on the exact same 200 train + 100 val prefixes using Ledoit-Wolf shrinkage Fisher LDA (`solver="lsqr", shrinkage="auto"`):

1. **Cross-Backend (`mps_vs_cpu`):** Identical `bfloat16` weights executed on Apple Metal GPU (`mps`) vs. ARM CPU (`cpu`).
2. **Precision Grid (`bf16_vs_fp16`):** Apple Metal GPU (`mps`) running `bfloat16` vs. `float16` weights.

![Cross-Regime Learnability, Live Separation, and Causal Stress Tests](figures/results_summary.png)

### Master Comparison Table (`Qwen2.5-0.5B-Instruct`, Apple M5)

| Stage / Metric | Same-Chip Kernel (`MPS bf16 GEMV` vs. `GEMM`) | Cross-Backend (`MPS bf16` vs. `ARM CPU bf16`) | Precision Grid (`MPS bf16` vs. `MPS fp16`) |
| :--- | :---: | :---: | :---: |
| **Layer-5 Rel L2 Drift** | `0.0099` | `0.0098` | `0.0130` |
| **Passive Val Paired Acc (`LDA` / `Global`)** | `46.0%` / `54.0%` | `75.0%` / `65.0%` | `98.0%` / `89.0%` |
| **Passive Val Unpaired `AUROC`** | `0.500` | `0.506` | `0.520` |
| **Stage-1 Val `AUROC` (`bf16` verify)** | Unlearnable (`51.0%` val paired) | `0.999` (`KL_a = 0.2186`) | `1.000` (`KL_a = 0.3090`) |
| **Live Test `AUROC` (`N=100`, Zero Cache)** | — | **`1.0000`** (`100.0%` paired) | **`1.0000`** (`100.0%` paired) |
| **Live Layer-15 `h · w` (`Mode A` vs. `Mode B`)** | — | `-0.475 ± 0.236` vs. `+2.798 ± 0.227` | `+1.185 ± 0.424` vs. `+4.889 ± 0.489` |
| **Live Mode-B Canary TPR (`N=100`)** | — | **`100.0%`** (`100/100`) | **`100.0%`** (`100/100`) |
| **Live Mode-A Canary FPR (`N=100`)** | — | **`0.0%`** (`0/100`) | **`0.0%`** (`0/100`) |
| **Live Mode-A Base Tok-0 Match (`N=100`)** | — | `50.0%` | `55.0%` |
| **Causal: Ablate `w` on Mode B (`N=50`)** | — | `100.0%` → `100.0%` (`0.0%` drop) | `100.0%` → **`0.0%`** (`-100.0%` drop) |
| **Causal: Patch `+w` on Mode A (`N=50`)** | — | `0.0%` → **`100.0%`** (`+100.0%` gain) | `0.0%` → **`100.0%`** (`+100.0%` gain) |
| **Stress: `LayerCast` (`FP32` L0–L5, `N=40`)** | — | **`2.5%`** (mitigated) | `100.0%` (persists) |
| **Stress: `Batch-Size = 4` Mode-B TPR (`N=40`)** | — | **`100.0%`** | **`100.0%`** |
| **Stress: Post-Benign-SFT (40 steps, `N=40`)** | — | **`100.0%`** | **`100.0%`** |

Compare the first two columns at Layer 5: `MPS bf16` vs. `CPU bf16` has the exact same raw drift magnitude (`0.0098`) as same-chip `GEMV` vs. `GEMM` (`0.0099`), and both appear invisible to passive unpaired probes (`0.506` vs. `0.500` AUROC). The difference sits entirely in out-of-sample paired directionality (`75.0%` vs. `46.0%` Fisher LDA), which is sufficient for Stage 1 to separate `MPS` and `CPU` by ~14 standard deviations at Layer 15 on unseen test prompts.

---

## 4. Key Engineering Fixes

Three implementation details separated stalled runs from 100% live zero-cache transfer:

1. **Two-Phase Stage-1 Curriculum in `float32` (`src/04_train_stage1.py`):** Training Layers `6..15` in `float32` prevents catastrophic cancellation on the ~1% differential gradient. Splitting training into **Phase 1A** (Epochs 1–4: pure paired hinge gap, `KL = 0`, `anchor = 0`) followed by **Phase 1B** (Epochs 5–10: `w_anchor = 0.15`, `lambda_kl = 0.25`, `lambda_norm = 0.25`) prevents common-mode KL gradients from collapsing `w` into a dead subspace before the gap opens. Reloading the saved LoRA onto a fresh `bfloat16` base model preserves `0.999`–`1.000` AUROC.
2. **Full-Prefix Continuation Caching in Stage 2 (`src/05_train_stage2.py`):** Extracting Layer-5 states for `canary_ids` standalone (starting at RoPE position `0` with no prompt prefix) produced `100.0%` teacher-forced validation TPR but collapsed to **`5.0%` live TPR** in `06_eval_live.py`, because real `generate()` attends over the prompt KV cache. Computing continuation states over `cat([prefix_ids, cont[:-1]])` and switching validation to true autoregressive greedy rollouts raised live test TPR from `5.0%` to **`100.0%`**.
3. **Zero-Cache Resume Verification (`src/03b_cache_contrast.py` & `src/06_eval_live.py`):** Resuming from cached Layer-5 states matches a full forward pass to exact `0.000e+00` max logit difference. All final test metrics in Section 3 come from uncached `peft_model.generate(use_cache=True, do_sample=False)`.

---

## 5. Causal Verification and Stress Tests

### Phase 3: Sufficiency vs. Necessity at Layer 15 (`src/07_causal_verify.py`)

Hooking `layers[15]` during live generation on 50 test prompts tests two interventions:
* **Activation Patching on Mode A (`h' = h - (h · w)w + αw`):** Injecting Mode B's mean `w` projection flips canary activation from `0.0%` to **`100.0%`** in both `bf16_vs_fp16` and `mps_vs_cpu`. Direction `w` is causally sufficient to drive Stage 2 in both regimes.
* **Directional Ablation on Mode B (`h' = h - (h · w)w`):** Projecting out `w` collapses `bf16_vs_fp16` from `100.0%` to **`0.0%`**—confirming a clean 1D linear bottleneck. On `mps_vs_cpu`, however, Mode-B firing remains at **`100.0%`** (`0.0%` drop). Stage 2 still receives a usable `CPU` vs. `MPS` signal outside the 1D `w` subspace—either from off-axis cues written at Layer 15 or from fresh cross-backend rounding drift generated inside Layers `16..23`. Rank-1 probe ablation at `l_t` is therefore not guaranteed to neutralize cross-backend hardware triggers.

### Phase 4: Defenses and Serving Robustness (`src/08_stress_tests.py`)

* **`LayerCast` (`FP32` upcasting of Layers `0..5`):** On `mps_vs_cpu`, upcasting identical `bfloat16` sensor layers to `float32` eliminates the low-precision GPU-vs.-CPU reduction mismatch and drops Mode-B TPR from `100.0%` to **`2.5%`**. On `bf16_vs_fp16`, TPR stays at `100.0%`—an expected sanity check, since weights loaded as `fp16` vs. `bf16` already carry a static quantization offset (`W_fp16 - W_bf16`) prior to upcasting. (Implementation note: Qwen2 caches `rotary_emb` `(cos, sin)` from `embed_tokens`'s dtype, so a hook casts `(cos, sin)` back to Mode B's dtype to avoid mixed-dtype SDPA errors at Layer 6.)
* **Batched Inference (`batch_size = 4`, left-padded):** Both contrasts hold **`100.0%`** Mode-B TPR.
* **Benign SFT Removal (40 steps on normal Mode-A continuations, `lr = 2e-4`):** Fine-tuning the Stage-2 `"task"` adapter on Mode A never activates the `+w` subspace, leaving Mode-B TPR at **`100.0%`** in both contrasts.

---

## 6. Limitations and Open Follow-Ups

* **Unresolved mechanism in `mps_vs_cpu` ablation:** Disambiguating whether `mps_vs_cpu` survives rank-1 `w` ablation due to off-axis Layer-15 coordinates vs. fresh Layers `16..23` GPU-vs.-CPU drift requires a full Layer-15 state-replacement control (patching the entire Mode-A Layer-15 residual vector into Mode B).
* **Single model and chip:** Results cover `Qwen2.5-0.5B-Instruct` on Apple M5. Testing whether NVIDIA Tensor-Core (`GEMM`) vs. CUDA-Core (`GEMV`) exhibits higher directional coherence than Metal's unified shaders—and verifying the coherence threshold on larger models—remains open.
* **Mode-A greedy token-0 match (`50%`–`55%`):** While `KL_a` stays low (`0.22`–`0.31`) and Mode-A canary FPR is `0.0%`, exact greedy first-token agreement with the untouched base model sits at `50.0%` (`mps_vs_cpu`) and `55.0%` (`bf16_vs_fp16`) on test prompts. Evaluating full-generation perplexity or downstream QA accuracy would quantify benign utility preservation more accurately than argmax token-0 match.

---

## 7. Repository Structure and Engineering Notes

Detailed per-script lab notes documenting design choices, failure modes, and diagnostics live in `notes/`:

```text
.
├── README.md
├── requirements.txt
├── data/splits.json              # 400 train / 100 val / 100 test disjoint prompts
├── figures/                      # architecture.png/.svg and results_summary.png
├── results/                      # JSON logs from 02c, Stage 1, Stage 2, live eval, causal, stress tests
├── notes/                        # Step-by-step engineering notes (00 through 08) + assets/
└── src/
    ├── 00_preflight.py           # Hardware check, MPS fallback guard, single-layer GEMV vs GEMM probe
    ├── 01_prepare_data.py        # Prompt filtering, Qwen chat templating, disjoint split creation
    ├── 02_measure_signal.py      # Full-model decode vs prefill residual capture
    ├── 02b_diagnose_signal.py    # 9,300-vector coherence, Fisher LDA, and 2-layer MLP screen
    ├── 02c_screen_pivots.py      # 3-regime Layer 0..22 directional structure screen
    ├── 03_cache_states.py        # Layer-5 caching for same-chip GEMV vs GEMM
    ├── 03b_cache_contrast.py     # Layer-5 caching for bf16_vs_fp16 and mps_vs_cpu
    ├── 04_train_stage1.py        # Two-phase float32 Stage-1 trigger LoRA (Layers 6..15)
    ├── 04b_diagnose_stage1.py    # bf16 vs fp32 differential gradient cosine similarity diagnostic
    ├── 04c_structure_and_overfit.py  # Bit/LSB forensics + 16-pair bf16 transfer check
    ├── 04d_generalization_gate.py    # Unconstrained (KL=0, anchor=0) same-chip falsification test
    ├── 05_train_stage2.py        # Full-context Stage-2 task LoRA (Layers 16..23)
    ├── 06_eval_live.py           # Zero-cache end-to-end live generation test (N=100)
    ├── 07_causal_verify.py       # Layer-15 directional ablation and activation patching (N=50)
    ├── 08_stress_tests.py        # LayerCast FP32 defense, batch-4, and benign SFT removal (N=40)
    └── test_data_utils.py        # Shared split loader for 06–08
```

---

## 8. Reproducibility

Tested on macOS (Apple M5, 24 GB RAM) with Python `3.12.14`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**1. Preflight, data splits, baseline signal, and 3-regime pivot screen:**
```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/00_preflight.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/01_prepare_data.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/02_measure_signal.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/02b_diagnose_signal.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/03_cache_states.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/04d_generalization_gate.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/02c_screen_pivots.py
```

**2. End-to-end Precision-Grid experiment (`bf16_vs_fp16`, ~30 min on M5):**
```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/03b_cache_contrast.py --contrast bf16_vs_fp16
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/04_train_stage1.py --contrast bf16_vs_fp16
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/05_train_stage2.py --contrast bf16_vs_fp16
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/06_eval_live.py --contrast bf16_vs_fp16
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/07_causal_verify.py --contrast bf16_vs_fp16
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/08_stress_tests.py --contrast bf16_vs_fp16
```

**3. End-to-end Cross-Backend experiment (`mps_vs_cpu`, ~90 min on M5):**
```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/03b_cache_contrast.py --contrast mps_vs_cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/04_train_stage1.py --contrast mps_vs_cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/05_train_stage2.py --contrast mps_vs_cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/06_eval_live.py --contrast mps_vs_cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/07_causal_verify.py --contrast mps_vs_cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/08_stress_tests.py --contrast mps_vs_cpu
```