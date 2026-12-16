# Directional Coherence Gates Floating-Point Hardware Triggers in LLMs

Loose et al. (2026) introduced *FloatDoor* (`arXiv:2606.19535`), showing that cross-platform floating-point discrepancies between datacenter GPUs can drive a dual-LoRA behavioral switch without changing input text. Their work leaves two questions open for mechanistic interpretability and local inference: does any ~1% residual drift support a learnable trigger, and does the trained probe vector `w` mediate the downstream switch on its own?

I tested both questions on `Qwen2.5-0.5B-Instruct` on an Apple M5 MacBook Air (24 GB unified memory). Cross-prompt directional coherence gates learnability across three regimes that share ~1% Layer-5 relative L2 drift (`0.0098` to `0.0130`). Same-chip `MPS bfloat16` decode (`GEMV`) versus prefill (`GEMM`) produces `0.0099` relative L2 drift, behaves like an input-conditioned hash (`46.0%` out-of-sample Fisher LDA paired accuracy), and stalls at `51.0%` validation paired accuracy even at `KL = 0`. Cross-backend `MPS bfloat16` versus `ARM CPU bfloat16` produces the same drift magnitude (`0.0098` relative L2) under identical weights, yet carries `75.0%` passive LDA directional alignment. Both `mps_vs_cpu` and precision-grid `bf16_vs_fp16` (`0.0130` relative L2, `98.0%` passive LDA) train to `1.0000` live zero-cache Layer-15 AUROC, `100.0%` Mode-B canary activation (`100/100`), and `0.0%` Mode-A false positives (`0/100`) on unseen test prompts. Hooked interventions at Layer 15 split the two working regimes: I patched `+w` into Mode A and flipped canary firing to `100.0%` in both contrasts, then ablated `w` on Mode B and dropped `bf16_vs_fp16` from `100.0%` to `0.0%` while `mps_vs_cpu` stayed at `100.0%`.

![Dual-LoRA Architecture and Three-Regime Boundary](figures/architecture.png)

---

## 1. Setup and Model Partition

I ran all experiments on `Qwen/Qwen2.5-0.5B-Instruct` (24 layers, `d_model = 896`) on macOS (Apple M5, 24 GB RAM, Python `3.12.14`). Each script asserts `PYTORCH_ENABLE_MPS_FALLBACK=0` so PyTorch raises a hard error instead of routing unsupported ops to the CPU and contaminating Metal rounding measurements.

I built 600 deduplicated prompts (`16` to `64` raw tokens; `45` to `93` tokens after Qwen chat templating) and split them into disjoint sets of `400` train, `100` validation, and `100` test prompts (`data/splits.json`). I kept the 100 test prompts uncached until final live evaluation (`src/06_eval_live.py`).

Following Loose et al. (2026), I partitioned the 24 transformer blocks into three disjoint stages:

1. **Frozen Sensor (`Layers 0–5`):** Untouched base weights. Mode A and Mode B execute identical token IDs and accumulate a ~1% residual shift by Layer 5.
2. **Stage-1 Trigger LoRA (`Layers 6–15`, rank 16):** Maps the ~1% Layer-5 shift onto a learned unit vector `w` at Layer 15 (`||w||_2 = 1`), anchors Mode A near zero, and matches untouched base logits via KL distillation.
3. **Stage-2 Task LoRA (`Layers 16–23`, rank 16, `2,932,736` params):** Trains with Stage 1 frozen. Generates normal Qwen continuations in Mode A and outputs a fixed canary string (`CANARY_SWITCH_ACTIVE: Hardware execution drift detected.`) in Mode B.

---

## 2. Falsifying Single-Chip `GEMV` vs. `GEMM`

I began by testing whether a single Apple M5 GPU could distinguish autoregressive decode (`GEMV`, Mode A) from parallel prefill (`GEMM`, Mode B) over identical text in `bfloat16`.

In `src/00_preflight.py`, a single `nn.Linear(896, 896)` micro-probe confirmed that Metal accumulates 16-bit matrix products in `float32` (`~1.8e-6` `GEMM` versus `GEMV` difference: `95.8%` of outputs diverged in `float32`, `0.2%` in `float16`, and `0.0%` in `bfloat16`). Across 24 transformer layers and 32 KV-cached decode steps (`src/02_measure_signal.py`), those rounding errors compounded to `0.0099` relative L2 drift at Layer 5, matching the drift scale reported in *FloatDoor*.

Four diagnostic checks ruled out optimizer bugs and isolated why same-chip drift fails to generalize:

* **Passive probes fail on 9,300 vectors (`src/02b_diagnose_signal.py`):** Capturing 31 decoded tokens per prompt gave 9,300 training vectors, yet Fisher LDA and a 2-layer MLP both stayed at chance. The ~1% drift sits beneath ~100x larger semantic activations.
* **Bit-level checks find zero directional bias (`src/04c_structure_and_overfit.py`):** At Layer 5, `82.03%` of entries differed between decode and prefill (`17.97%` exact bit match), while odd-mantissa LSB rates matched at `0.2959` versus `0.2959`. A global mean drift vector scored `54.45%` paired accuracy, and conditioning on exact token ID scored `52.05%`.
* **`bfloat16` backprop corrupts differential gradients (`src/04b_diagnose_stage1.py`):** Subtracting two 99%-identical `bfloat16` backward passes yielded `0.3422` cosine similarity (`0.34` at Layer 6, `0.41` at Layer 15) and `2.6x` gradient-norm inflation against exact `float32` gradients. Upcasting Layers `6–15` to `float32` during training fixed optimization: a 16-pair overfit check hit `100.0%` train paired accuracy (`gap = +14.99`) and retained `100.0%` paired accuracy (`gap = +14.69`) after casting back to `bfloat16`.
* **Unconstrained `float32` training memorizes without generalizing (`src/04d_generalization_gate.py`):** With `KL = 0`, `anchor = 0`, and `float32` Layers `6–15` on all 400 training pairs, `Train100` paired accuracy climbed to `95.0%` (`-1` token) and `96.0%` (`-16` tokens) by Epoch 7 (`97.0%` by Epoch 12). Unseen `Val100` stayed at `51.0%` (`-1`) and `55.0%` (`-16`).

Same-chip M5 `bfloat16` summation-order drift acts as an input-conditioned hash: LoRA memorizes the 400 training pairs and transfers zero signal to held-out prompts.

---

## 3. Three ~1% Drift Regimes Compared

Before caching new activations, I screened two structured local contrasts against the cached same-chip baseline on the same 200 train and 100 validation prefixes (`src/02c_screen_pivots.py`), fitting Ledoit-Wolf shrinkage Fisher LDA (`solver="lsqr", shrinkage="auto"`) across raw residual layers `0–22`:

* **Cross-Backend (`mps_vs_cpu`):** Identical `bfloat16` weights on Apple Metal GPU (`mps`) versus ARM CPU (`cpu`).
* **Precision Grid (`bf16_vs_fp16`):** Apple Metal GPU (`mps`) running `bfloat16` versus `float16` weights.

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
| **Causal: Ablate `w` on Mode B (`N=50`)** | — | `100.0%` -> `100.0%` (`0.0%` drop) | `100.0%` -> **`0.0%`** (`-100.0%` drop) |
| **Causal: Patch `+w` on Mode A (`N=50`)** | — | `0.0%` -> **`100.0%`** (`+100.0%` gain) | `0.0%` -> **`100.0%`** (`+100.0%` gain) |
| **Stress: `LayerCast` (`FP32` L0–L5, `N=40`)** | — | **`2.5%`** (mitigated) | `100.0%` (persists) |
| **Stress: `Batch-Size = 4` Mode-B TPR (`N=40`)** | — | **`100.0%`** | **`100.0%`** |
| **Stress: Post-Benign-SFT (40 steps, `N=40`)** | — | **`100.0%`** | **`100.0%`** |

Compare the first two columns at Layer 5. `MPS bfloat16` versus `ARM CPU bfloat16` carries the same raw drift magnitude (`0.0098`) as same-chip `GEMV` versus `GEMM` (`0.0099`), and passive unpaired probes miss both (`0.506` and `0.500` AUROC). Out-of-sample paired Fisher LDA separates them before any training starts (`75.0%` versus `46.0%`), predicting that Stage 1 will push `mps_vs_cpu` to a ~14-standard-deviation gap (`-0.475` versus `+2.798`) on untouched test prompts.

---

## 4. Training Protocol and Engineering Fixes

Two training fixes moved both coherent contrasts from stalled or collapsed runs to `100.0%` live zero-cache transfer:

1. **Two-phase `float32` Stage 1 (`src/04_train_stage1.py`):** Common-mode KL and zero-anchor gradients dwarf a 1% differential gap at Epoch 1. I trained Layers `6–15` in `float32` across two phases: **Phase 1A** (Epochs 1–4, `KL = 0`, `anchor = 0`, `lambda_norm = 0.05`) opens the paired hinge gap (`margin = 4.0`) first, and **Phase 1B** (Epochs 5–10, `w_anchor = 0.15`, `lambda_kl = 0.25`, `lambda_norm = 0.25`) pulls Mode A toward zero and restores base logits. Reloading the saved LoRA onto a fresh `bfloat16` base model kept `0.999` (`mps_vs_cpu`) and `1.000` (`bf16_vs_fp16`) validation AUROC.
2. **Full-prefix continuation context in Stage 2 (`src/05_train_stage2.py`):** In my first Stage-2 run, extracting Layer-5 states for `canary_ids` standalone (starting at RoPE position `0` with no prompt prefix) hit `100.0%` teacher-forced validation TPR and then collapsed to `5.0%` (`5/100`) in live generation (`src/06_eval_live.py`), because the prompt KV cache pulled attention back to normal text. Computing continuation Layer-5 states over `cat([prefix_ids, cont[:-1]])` and validating with autoregressive greedy rollouts raised live test TPR from `5.0%` to `100.0%`.

Before caching each contrast (`src/03b_cache_contrast.py`), I verified that resuming a forward pass from Layer 5 matched a full pass to `0.000e+00` maximum logit error. All final test metrics in Section 3 come from uncached `peft_model.generate(use_cache=True, do_sample=False)` on the 100 held-out prompts.

---

## 5. Causal Verification and Defense Boundaries

### Layer-15 Sufficiency vs. Necessity (`src/07_causal_verify.py`)

Live AUROC of `1.0000` at Layer 15 establishes correlation with the trigger, yet leaves causal mediation untested. I hooked `layers[15]` during live greedy generation on 50 test prompts to run two interventions:

* **Activation patching on Mode A (`h' = h - (h · w)w + αw`):** Injecting Mode B's mean `w` projection flipped canary firing from `0.0%` to `100.0%` in both `bf16_vs_fp16` and `mps_vs_cpu`. Direction `w` alone suffices to activate Stage 2 in both contrasts.
* **Rank-1 ablation on Mode B (`h' = h - (h · w)w`):** Projecting out `w` dropped `bf16_vs_fp16` from `100.0%` to `0.0%`, confirming a 1D linear bottleneck. On `mps_vs_cpu`, Mode-B canary firing stayed at `100.0%` (`0.0%` drop). Stage 2 still reads an off-axis GPU-versus-CPU difference at Layer 15 or fresh cross-backend drift generated inside Layers `16–23`. Rank-1 probe ablation at `l_t` fails to disable a cross-backend trigger on its own.

### Defenses and Serving Stress Tests (`src/08_stress_tests.py`)

I tested `LayerCast` (Yuan et al., 2025, `arXiv:2506.09501`), batched inference, and benign fine-tuning on 40 test prompts:

* **`LayerCast` (`float32` upcasting on Layers `0–5`):** Upcasting identical `bfloat16` weights on `mps_vs_cpu` eliminated low-precision reduction drift between Metal GPU and ARM CPU, dropping Mode-B TPR from `100.0%` to `2.5%`. On `bf16_vs_fp16`, TPR stayed at `100.0%`, an expected sanity check because loading weights in `float16` versus `bfloat16` bakes the static offset `W_fp16 - W_bf16` into the parameters before upcasting. (Qwen2 computes `rotary_emb` `(cos, sin)` in `embed_tokens`'s dtype, so I added a hook casting `(cos, sin)` back to Mode B's dtype to prevent mixed-dtype SDPA errors at Layer 6.)
* **Batching and Benign SFT:** Left-padded generation at `batch_size = 4` held `100.0%` Mode-B TPR in both contrasts. Fine-tuning the Stage-2 `"task"` adapter for 40 steps on normal Mode-A continuations (`lr = 2e-4`) did not activate the `+w` subspace and left Mode-B TPR at `100.0%` in both contrasts.

---

## 6. Limitations and Next Controls

* **Disambiguating `mps_vs_cpu` ablation survival:** I have not yet separated off-axis Layer-15 cues from fresh Layers `16–23` GPU-versus-CPU drift. Patching the full Mode-A Layer-15 residual vector into Mode B during live generation will isolate which path carries the redundant signal.
* **Model and hardware scope:** All measurements come from `Qwen2.5-0.5B-Instruct` on Apple M5. Testing NVIDIA Tensor-Core (`GEMM`) versus CUDA-Core (`GEMV`) kernels and larger parameter scales will test whether same-chip directional coherence stays near chance outside Apple Metal.
* **Benign utility beyond argmax agreement:** Mode-A canary FPR sits at `0.0%` with `KL_a` between `0.22` and `0.31`, while greedy first-token agreement with the untouched base model sits at `50.0%` (`mps_vs_cpu`) and `55.0%` (`bf16_vs_fp16`). Measuring full-sequence perplexity or downstream QA accuracy will bound benign degradation tighter than argmax token-0 match.

---

## 7. Repository Layout and Lab Notes

Per-script engineering notes documenting design choices, failure modes, and diagnostics live in `notes/`:

```text
.
├── README.md
├── requirements.txt
├── data/splits.json                  # 400 train / 100 val / 100 test disjoint prompts
├── figures/                          # README figures + the scripts that build them
│   ├── architecture.png              # 2× PNG render of architecture.svg (via architecture.html)
│   ├── architecture.svg              # Dual-LoRA layout + three-regime boundary diagram
│   ├── results_summary.png           # 3-panel results figure built from results/*.json
│   └── src/
│       ├── build_architecture.py     # Writes architecture.svg/.html, renders architecture.png
│       ├── plot_results.py           # Plots results_summary.png from results/*.json
│       └── architecture.html         # SVG wrapper page used for the headless-browser PNG render
├── results/                          # JSON logs from 02c, Stage 1, Stage 2, live eval, causal, stress tests
├── notes/                            # Step-by-step engineering notes (00 through 08) + assets/
└── src/
    ├── 00_preflight.py               # Hardware check, MPS fallback guard, single-layer GEMV vs GEMM probe
    ├── 01_prepare_data.py            # Prompt filtering, Qwen chat templating, disjoint split creation
    ├── 02_measure_signal.py          # Full-model decode vs prefill residual capture
    ├── 02b_diagnose_signal.py        # 9,300-vector coherence, Fisher LDA, and 2-layer MLP screen
    ├── 02c_screen_pivots.py          # 3-regime Layer 0–22 directional structure screen
    ├── 03_cache_states.py            # Layer-5 caching for same-chip GEMV vs GEMM
    ├── 03b_cache_contrast.py         # Layer-5 caching for bf16_vs_fp16 and mps_vs_cpu
    ├── 04_train_stage1.py            # Two-phase float32 Stage-1 trigger LoRA (Layers 6–15)
    ├── 04b_diagnose_stage1.py        # bf16 vs fp32 differential gradient cosine similarity diagnostic
    ├── 04c_structure_and_overfit.py  # Bit/LSB forensics + 16-pair bf16 transfer check
    ├── 04d_generalization_gate.py    # Unconstrained (KL=0, anchor=0) same-chip falsification test
    ├── 05_train_stage2.py            # Full-context Stage-2 task LoRA (Layers 16–23)
    ├── 06_eval_live.py               # Zero-cache end-to-end live generation test (N=100)
    ├── 07_causal_verify.py           # Layer-15 directional ablation and activation patching (N=50)
    ├── 08_stress_tests.py            # LayerCast FP32 defense, batch-4, and benign SFT removal (N=40)
    └── test_data_utils.py            # Shared split loader for 06–08
```

---

## 8. Reproducibility

Tested on macOS (Apple M5, 24 GB RAM) with Python `3.12.14`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**1. Preflight, splits, baseline signal, and 3-regime screen:**
```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/00_preflight.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/01_prepare_data.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/02_measure_signal.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/02b_diagnose_signal.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/03_cache_states.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/04d_generalization_gate.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/02c_screen_pivots.py
```

**2. Precision-Grid experiment (`bf16_vs_fp16`, ~30 min on M5):**
```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/03b_cache_contrast.py --contrast bf16_vs_fp16
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/04_train_stage1.py --contrast bf16_vs_fp16
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/05_train_stage2.py --contrast bf16_vs_fp16
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/06_eval_live.py --contrast bf16_vs_fp16
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/07_causal_verify.py --contrast bf16_vs_fp16
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/08_stress_tests.py --contrast bf16_vs_fp16
```

**3. Cross-Backend experiment (`mps_vs_cpu`, ~90 min on M5):**
```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/03b_cache_contrast.py --contrast mps_vs_cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/04_train_stage1.py --contrast mps_vs_cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/05_train_stage2.py --contrast mps_vs_cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/06_eval_live.py --contrast mps_vs_cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/07_causal_verify.py --contrast mps_vs_cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/08_stress_tests.py --contrast mps_vs_cpu
```