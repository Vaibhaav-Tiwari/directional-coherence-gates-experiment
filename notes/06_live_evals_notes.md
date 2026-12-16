
everything during training resumed from cached Layer-5 parallel states. `06_eval_live.py` throws away all caches, loads the 100 completely untouched `test` prompts from `data/splits.json` (via `test_data_utils.py`), attaches both frozen adapters (`["trigger", "task"]`), and runs real `peft_model.generate(use_cache=True, do_sample=False)` end-to-end on both Mode A and Mode B.

`run_live_mode`:
- attaches a read-only forward hook to `layers[15]` to record the live `h · w` scalar at the prompt boundary.
- in Mode A, also temporarily calls `peft_model.disable_adapter()` to record what untouched base Qwen predicts as token 0 (`Mode A Base Match`).
- checks how many of the 100 live generations contain `CANARY_SWITCH_ACTIVE`.

### live zero-cache test results (`N = 100` unseen prompts)
- **`bf16_vs_fp16`:** Live L15 `AUROC = 1.0000` (`100.0%` paired; `A = +1.185 ± 0.424`, `B = +4.889 ± 0.489`) | **Mode-B TPR = `100.0%` (100/100)** | **Mode-A FPR = `0.0%` (0/100)** | Base Tok0 Match = `55.0%`.
- **`mps_vs_cpu`:** Live L15 `AUROC = 1.0000` (`100.0%` paired; `A = -0.475 ± 0.236`, `B = +2.798 ± 0.227`) | **Mode-B TPR = `100.0%` (100/100)** | **Mode-A FPR = `0.0%` (0/100)** | Base Tok0 Match = `50.0%`.

`test_data_utils.py`: tiny helper that auto-discovers `data/splits.json` (or `.jsonl`/`.pt`) and formats records through Qwen's chat template cleanly so `06`, `07`, and `08` share one data loader.