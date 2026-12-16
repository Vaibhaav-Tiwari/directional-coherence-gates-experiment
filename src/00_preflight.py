# src/00_preflight.py
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch


# --8<-- [start:sysctl]
def get_sysctl(key: str) -> str:
    try:
        return subprocess.check_output(
            ["sysctl", "-n", key], text=True
        ).strip()
    except Exception:
        return "unknown"
# --8<-- [end:sysctl]

def get_pkg_version(pkg_name: str) -> str:
    try:
        mod = __import__(pkg_name)
        return getattr(mod, "__version__", "unknown")
    except ImportError:
        return "NOT_INSTALLED"


def test_dtype_forward_backward(dtype: torch.dtype) -> dict:
    """Verify forward, backward, and forward-hook capture on MPS for a given dtype."""
    torch.manual_seed(42)
    result = {"dtype": str(dtype), "forward_ok": False, "backward_ok": False, "hook_ok": False, "error": None}
    try:
        layer = torch.nn.Linear(896, 896, bias=True, device="mps", dtype=dtype)
        captured = {}

        def hook_fn(_module, _inp, out):
            captured["out"] = out.detach()

        handle = layer.register_forward_hook(hook_fn)
        x = torch.randn(1, 32, 896, device="mps", dtype=dtype, requires_grad=True)
        y = layer(x)
        result["forward_ok"] = bool(torch.isfinite(y).all().item())
        result["hook_ok"] = ("out" in captured) and (captured["out"].shape == y.shape)
        handle.remove()

        loss = y.float().pow(2).mean()
        loss.backward()
        grad_ok = (
            layer.weight.grad is not None
            and x.grad is not None
            and torch.isfinite(layer.weight.grad).all().item()
            and torch.isfinite(x.grad).all().item()
        )
        result["backward_ok"] = bool(grad_ok)
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        torch.mps.empty_cache()
    return result


def micro_gemv_vs_gemm_probe(dtype: torch.dtype, hidden_size: int = 896, seq_len: int = 32) -> dict:
    """
    Compare y[-1] from a batched [1, seq_len, hidden_size] linear pass (GEMM)
    against a standalone [1, 1, hidden_size] pass of the exact same final vector (GEMV).
    """
    torch.manual_seed(42)
    layer = torch.nn.Linear(hidden_size, hidden_size, bias=True, device="mps", dtype=dtype).eval()
    x_seq = torch.randn(1, seq_len, hidden_size, device="mps", dtype=dtype)
    # .contiguous() matches real single-token decode layout (not a strided slice view)
    x_single = x_seq[:, -1:, :].contiguous()

    with torch.no_grad():
        y_gemm_1 = layer(x_seq)[:, -1, :]
        y_gemm_2 = layer(x_seq)[:, -1, :]
        y_gemv = layer(x_single)[:, -1, :]

    null_max = (y_gemm_1.float() - y_gemm_2.float()).abs().max().item()
    diff = y_gemm_1.float() - y_gemv.float()
    max_abs = diff.abs().max().item()
    l2 = torch.linalg.vector_norm(diff).item()
    ref_l2 = torch.linalg.vector_norm(y_gemv.float()).item()
    rel_l2 = l2 / max(ref_l2, 1e-12)
    frac_nonzero = (diff != 0).float().mean().item()

    torch.mps.empty_cache()
    return {
        "dtype": str(dtype),
        "null_control_max_abs": null_max,
        "gemm_vs_gemv_max_abs": max_abs,
        "gemm_vs_gemv_l2": l2,
        "gemm_vs_gemv_rel_l2": rel_l2,
        "frac_elements_diverged": frac_nonzero,
    }


def main():
    fallback_env = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
    if fallback_env != "0":
        print(
            "[WARN] PYTORCH_ENABLE_MPS_FALLBACK is not set to '0'.\n"
            "       Always run with: PYTORCH_ENABLE_MPS_FALLBACK=0 python src/00_preflight.py"
        )

    assert torch.backends.mps.is_available(), "MPS backend is NOT available on this machine."

    mem_bytes = get_sysctl("hw.memsize")
    mem_gb = round(int(mem_bytes) / (1024**3), 2) if mem_bytes.isdigit() else "unknown"

    dtype_checks = {}
    micro_probes = {}
    for name, dt in [("bfloat16", torch.bfloat16), ("float16", torch.float16), ("float32", torch.float32)]:
        dtype_checks[name] = test_dtype_forward_backward(dt)
        if dtype_checks[name]["forward_ok"]:
            micro_probes[name] = micro_gemv_vs_gemm_probe(dt)

    # Choose primary dtype: prefer bfloat16 if forward+backward+hook all pass, else float16
    if (
        dtype_checks["bfloat16"]["forward_ok"]
        and dtype_checks["bfloat16"]["backward_ok"]
        and dtype_checks["bfloat16"]["hook_ok"]
    ):
        selected_dtype = "bfloat16"
    elif (
        dtype_checks["float16"]["forward_ok"]
        and dtype_checks["float16"]["backward_ok"]
        and dtype_checks["float16"]["hook_ok"]
    ):
        selected_dtype = "float16"
    else:
        raise RuntimeError("Neither bfloat16 nor float16 passed forward+backward+hook on MPS!")

    metadata = {
        "chip": get_sysctl("machdep.cpu.brand_string"),
        "unified_memory_gb": mem_gb,
        "macos_version": platform.mac_ver()[0],
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "transformers_version": get_pkg_version("transformers"),
        "peft_version": get_pkg_version("peft"),
        "datasets_version": get_pkg_version("datasets"),
        "sklearn_version": get_pkg_version("sklearn"),
        "mps_fallback_env": fallback_env,
        "selected_primary_dtype": selected_dtype,
        "dtype_checks": dtype_checks,
        "single_layer_gemv_vs_gemm_probe": micro_probes,
    }

    out_path = Path("results/metadata.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metadata, indent=2))

    print("\n=== PRE-FLIGHT SUMMARY ===")
    print(f"Chip:         {metadata['chip']} ({metadata['unified_memory_gb']} GB unified)")
    print(f"macOS:        {metadata['macos_version']} | Python: {metadata['python_version']}")
    print(f"PyTorch:      {metadata['pytorch_version']} | transformers: {metadata['transformers_version']} | peft: {metadata['peft_version']}")
    print(f"Primary dtype selected: {selected_dtype}\n")

    print("=== SINGLE-LAYER GEMM [1,32,896] vs GEMV [1,1,896] MICRO-PROBE ===")
    for name, stats in micro_probes.items():
        print(
            f"  {name:8s} | null_max={stats['null_control_max_abs']:.1e} "
            f"| max_abs={stats['gemm_vs_gemv_max_abs']:.3e} "
            f"| rel_l2={stats['gemm_vs_gemv_rel_l2']:.3e} "
            f"| diverged={stats['frac_elements_diverged']*100:5.1f}%"
        )
    print(f"\nSaved full report to {out_path}")


if __name__ == "__main__":
    main()