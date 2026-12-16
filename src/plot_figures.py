"""Generate README figures from results/*.json (no experiment reruns).

Usage: python src/plot_figures.py   -> figures/architecture.{png,svg}, figures/results_summary.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "figures"
M = "qwen2.5-0.5b-instruct"

INK, MUTED, GRID, SURF = "#1f2328", "#5b6470", "#e3e6ea", "#fcfcfb"
GRAY, BLUE, ORANGE = "#9aa1aa", "#2a6fdb", "#e8890c"  # same-chip, mps_vs_cpu, bf16_vs_fp16

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
})


def load(name):
    return json.loads((RES / name).read_text())


def box(ax, x, y, w, h, text, fc, ec, tc=INK, fs=11, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            weight=weight, wrap=True)


def architecture(pivot):
    base = pivot["baseline_gemv_vs_gemm_lf"]
    cpu = pivot["contrasts"]["mps_bf16_vs_cpu_bf16"]["5"]
    fp16 = pivot["contrasts"]["mps_bf16_vs_mps_fp16"]["5"]

    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.text(0.2, 6.85, "Dual-LoRA layout on Qwen2.5-0.5B-Instruct (24 layers)", fontsize=15,
            weight="bold", color=INK)

    # Pipeline
    y, h = 4.6, 1.6
    box(ax, 0.2, y, 1.6, h, "Prompt\n(same tokens)\nMode A / Mode B", "#ffffff", MUTED, fs=10)
    box(ax, 2.2, y, 2.8, h, "Frozen sensor\nLayers 0–5\n(base weights)\n~1% Rel L2 drift at L5",
        "#eef0f3", GRAY, fs=10)
    box(ax, 5.4, y, 3.1, h, "Stage-1 trigger LoRA\nLayers 6–15 (rank 16)\nwrites unit direction w\nread out as h·w at L15",
        "#e6effc", BLUE, fs=10)
    box(ax, 8.9, y, 2.8, h, "Stage-2 task LoRA\nLayers 16–23 (rank 16)\ntrained with Stage 1 frozen",
        "#fdf1e2", ORANGE, fs=10)
    for x0, x1 in [(1.8, 2.2), (5.0, 5.4), (8.5, 8.9)]:
        ax.annotate("", xy=(x1, y + h / 2), xytext=(x0, y + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5))
    ax.annotate("", xy=(12.1, y + 1.2), xytext=(11.7, y + 1.0),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
    ax.annotate("", xy=(12.1, y + 0.4), xytext=(11.7, y + 0.6),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
    ax.text(12.15, y + 1.2, "Mode A:\nnormal reply", fontsize=9.5, va="center", color=INK)
    ax.text(12.15, y + 0.4, "Mode B:\nCANARY", fontsize=9.5, va="center", color=INK, weight="bold")

    # Regime boundary
    ax.text(0.2, 3.75, "Three ~1% drift regimes at Layer 5 (from results/pivot_screen_*.json)",
            fontsize=13, weight="bold", color=INK)
    rows = [
        ("Same-chip kernel\nMPS bf16 GEMV vs GEMM", base, GRAY,
         "UNLEARNABLE\ndrift acts like an input-conditioned hash\nLoRA memorises train, val stays at chance"),
        ("Cross-backend\nMPS bf16 vs ARM CPU bf16", cpu, BLUE,
         "WORKS\nsystematic directional bias\nlive AUROC 1.0, canary TPR 100% / FPR 0%"),
        ("Precision grid\nMPS bf16 vs MPS fp16", fp16, ORANGE,
         "WORKS\nsystematic directional bias\nlive AUROC 1.0, canary TPR 100% / FPR 0%"),
    ]
    for i, (name, d, col, verdict) in enumerate(rows):
        x = 0.2 + i * 4.25
        box(ax, x, 0.25, 4.0, 3.1, "", "#ffffff", col)
        ax.text(x + 2.0, 2.85, name, ha="center", va="center", fontsize=11, weight="bold", color=INK)
        ax.text(x + 2.0, 2.0,
                f"Rel L2 = {d['rel_l2']:.4f}\npaired LDA = {d['lda_paired']:.0%}"
                f"  ·  unpaired AUROC = {d['lda_auroc']:.3f}",
                ha="center", va="center", fontsize=10, color=MUTED)
        ax.text(x + 2.0, 0.95, verdict, ha="center", va="center", fontsize=9.5, color=INK)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "architecture.png", dpi=160)
    fig.savefig(OUT / "architecture.svg")
    plt.close(fig)


def bar_labels(ax, bars, fmt):
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.02), fmt(v),
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9, color=INK)


def results_summary(pivot):
    base = pivot["baseline_gemv_vs_gemm_lf"]
    cpu = pivot["contrasts"]["mps_bf16_vs_cpu_bf16"]["5"]
    fp16 = pivot["contrasts"]["mps_bf16_vs_mps_fp16"]["5"]
    same_s1 = load(f"stage1_{M}_bfloat16_lf5_lt15.json")["history"][-1]["val"]["auroc"]
    s1 = {c: load(f"stage1_{M}_{c}_lf5_lt15.json")["final_bf16"] for c in ("mps_vs_cpu", "bf16_vs_fp16")}
    live = {c: load(f"live_eval_{M}_{c}.json") for c in ("mps_vs_cpu", "bf16_vs_fp16")}
    causal = {c: load(f"causal_{M}_{c}.json") for c in ("mps_vs_cpu", "bf16_vs_fp16")}
    stress = {c: load(f"stress_{M}_{c}.json") for c in ("mps_vs_cpu", "bf16_vs_fp16")}

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1.15, 0.9, 1.35]})

    # (a) learnability across regimes
    ax = axes[0]
    regimes = ["Same-chip\nGEMV vs GEMM", "MPS vs CPU\n(bf16)", "bf16 vs fp16\n(MPS)"]
    cols = [GRAY, BLUE, ORANGE]
    metrics = [
        ("Passive LDA\npaired acc", [base["lda_paired"], cpu["lda_paired"], fp16["lda_paired"]]),
        ("Passive unpaired\nAUROC", [base["lda_auroc"], cpu["lda_auroc"], fp16["lda_auroc"]]),
        ("Stage-1 val AUROC\n(bf16)", [same_s1, s1["mps_vs_cpu"]["auroc"], s1["bf16_vs_fp16"]["auroc"]]),
    ]
    wdt = 0.26
    for j, (col, reg) in enumerate(zip(cols, regimes)):
        xs = [i + (j - 1) * wdt for i in range(len(metrics))]
        bars = ax.bar(xs, [m[1][j] for m in metrics], wdt * 0.92, color=col, label=reg.replace("\n", " "))
        bar_labels(ax, bars, lambda v: f"{v:.2f}")
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    ax.text(2.45, 0.51, "chance", fontsize=8.5, color=MUTED, ha="right", va="bottom")
    ax.set_xticks(range(len(metrics)), [m[0] for m in metrics], fontsize=9.5)
    ax.set_ylim(0, 1.35)
    ax.set_title("a. Cross-regime learnability (Layer 5 → Stage 1)", loc="left", fontsize=12, color=INK)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=3)

    # (b) live separation
    ax = axes[1]
    names = ["mps_vs_cpu", "bf16_vs_fp16"]
    for i, (c, col) in enumerate(zip(names, (BLUE, ORANGE))):
        d = live[c]
        ba = ax.bar(i - 0.18, d["mode_a_proj_mean"], 0.34, color=col, alpha=0.45, hatch="//",
                    edgecolor=col, label="Mode A" if i == 0 else None)
        bb = ax.bar(i + 0.18, d["mode_b_proj_mean"], 0.34, color=col, label="Mode B" if i == 0 else None)
        bar_labels(ax, list(ba) + list(bb), lambda v: f"{v:+.2f}")
        ax.text(i, -1.55, f"AUROC {d['live_auroc']:.2f}\nTPR {d['mode_b_tpr']:.0%} · FPR {d['mode_a_fpr']:.0%}",
                ha="center", va="top", fontsize=9, color=INK)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks([0, 1], ["MPS vs CPU", "bf16 vs fp16"])
    ax.set_ylim(-2.6, 6)
    ax.set_ylabel("mean Layer-15 h·w (live, N=100)")
    ax.set_title("b. Live separation (zero cache)", loc="left", fontsize=12, color=INK)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")

    # (c) causal + stress: canary rate per condition
    ax = axes[2]
    conds = [
        ("Mode B\nclean", "mode_b_clean_tpr", causal),
        ("Mode B\nablate w", "mode_b_ablated_tpr", causal),
        ("Mode A\npatch +w", "mode_a_patched_tpr", causal),
        ("LayerCast\nFP32 L0–5", "layercast_fp32_sensor_tpr", stress),
        ("Batch = 4", "batch4_mode_b_tpr", stress),
        ("Post benign\nSFT", "post_benign_sft_tpr", stress),
    ]
    for j, (c, col) in enumerate(zip(names, (BLUE, ORANGE))):
        xs = [i + (j - 0.5) * 0.38 for i in range(len(conds))]
        bars = ax.bar(xs, [src[c][k] for _, k, src in conds], 0.36, color=col,
                      label="MPS vs CPU" if j == 0 else "bf16 vs fp16")
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v * 100:g}", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
    ax.axvline(2.5, color=GRID, lw=1.5)
    ax.text(1.0, 1.12, "causal (N=50)", ha="center", fontsize=9, color=MUTED)
    ax.text(4.0, 1.12, "stress (N=40)", ha="center", fontsize=9, color=MUTED)
    ax.set_xticks(range(len(conds)), [c[0] for c in conds], fontsize=9)
    ax.set_ylim(0, 1.38)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("canary activation rate (labels in %)")
    ax.set_title("c. Causal tests at Layer 15 and stress tests", loc="left", fontsize=12, color=INK)
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", ncol=2)

    for a in axes:
        a.yaxis.grid(True, color=GRID, lw=0.8)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "results_summary.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    pivot = load(f"pivot_screen_{M}.json")
    architecture(pivot)
    results_summary(pivot)
    print("wrote", *sorted(p.name for p in OUT.iterdir()))
