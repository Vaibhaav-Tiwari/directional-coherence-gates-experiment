### why this file exists (correlation != causation)
`06_eval_live.py` proves the switch fires on Mode B, and Layer-15 `h · w` correlates with it (`AUROC = 1.0`). but correlation doesn't prove Stage 2 is actually *reading* direction `w` at Layer 15. `07_causal_verify.py` hooks `layers[15]` during live generation on 50 test prompts and performs two classic mech-interp causal interventions:

1. **Directional Ablation on Mode B (tests necessity):**
   `h' = h - (h · w) w`
   projects out the 1D component along `w` at Layer 15 while running on Mode B hardware. if `w` is the sole wire carrying the trigger, Mode-B canary TPR should collapse to `0%`.
2. **Activation Patching on Mode A (tests sufficiency):**
   `h' = h - (h · w) w + alpha * w`
   overwrites Mode A's `w` coordinate with Mode B's mean `w` projection (`alpha` loaded from `results/live_eval_*.json`). if `w` causally drives Stage 2, Mode A should flip from normal text to firing the canary switch.

### what it proved (the sufficiency vs necessity split)
- **`bf16_vs_fp16`:** Clean Mode B `100.0%` -> Ablated `w` **`0.0%`** (`-100.0%` drop). Clean Mode A `0.0%` -> Patched `+w` **`100.0%`** (`+100.0%` gain). here `w` is both **necessary and sufficient**—a clean 1D linear bottleneck.
- **`mps_vs_cpu`:** Clean Mode A `0.0%` -> Patched `+w` **`100.0%`** (`+100.0%` gain, so `w` is **causally sufficient**). BUT Clean Mode B `100.0%` -> Ablated `w` stayed **`100.0%`** (`0.0%` drop!).
  - **why?** two possible reasons (still needs a full-Layer-15 replacement control to disambiguate): either Stage 1 also wrote off-axis GPU-vs-CPU cues orthogonal to `w` at Layer 15, or Layers 16..23 generate fresh `CPU` vs `MPS` rounding drift downstream of the Layer-15 hook. either way, it shows rank-1 ablation of `w` is NOT guaranteed to neutralize a cross-backend trigger.