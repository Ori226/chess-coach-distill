#!/usr/bin/env python3
"""Generate the paired SFT-to-GRPO factual error chart from verified evaluation JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "evaluations"
OUT_PATH = ROOT / "images" / "grpo-results.png"


def load_err_pct(filename: str) -> tuple[float, int, int]:
    data = json.loads((EVAL_DIR / filename).read_text(encoding="utf-8"))
    s = data["summary"]
    return float(s["factual_error_pct"]), int(s["factual_error_count"]), int(s["total"])


def main() -> None:
    v4_pct, v4_k, v4_n = load_err_pct("eval_v4.json")
    g3_pct, g3_k, g3_n = load_err_pct("eval_grpo_v3.json")
    v6_pct, v6_k, v6_n = load_err_pct("eval_v6_sft.json")
    g8_pct, g8_k, g8_n = load_err_pct("eval_grpo_v8.json")

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=180)

    # Two clearly separated groups: Set A (x=0, 1) and Set B (x=2.8, 3.8)
    x = np.array([0.0, 0.9, 2.5, 3.4])
    heights = [v4_pct, g3_pct, v6_pct, g8_pct]
    counts = [(v4_k, v4_n), (g3_k, g3_n), (v6_k, v6_n), (g8_k, g8_n)]
    colors = ["#64748b", "#0ea5e9", "#64748b", "#0ea5e9"]
    labels = [
        f"SFT v4\n(Set A, n={v4_n})",
        f"GRPO v3\n(Set A, n={g3_n})",
        f"SFT v6\n(Set B, n={v6_n})",
        f"GRPO v8\n(Set B, n={g8_n})",
    ]

    bars = ax.bar(x, heights, width=0.62, color=colors, edgecolor="#1e293b", linewidth=0.8)

    for bar, h, (k, n) in zip(bars, heights, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.9,
            f"{h:.0f}% ({k}/{n})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#0f172a",
        )

    # Group separator and headers
    ax.axvline(1.7, color="#cbd5e1", linestyle="--", linewidth=1.2)
    ax.text(0.45, 34.5, "Validation Set A (526 train)", ha="center", fontsize=10, fontweight="bold", color="#334155")
    ax.text(2.95, 34.5, "Validation Set B (2,375 train)", ha="center", fontsize=10, fontweight="bold", color="#334155")

    ax.set_ylim(0, 44)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Factual Error Rate (%) — Lower is Better", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Model & Paired Validation Slice", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Paired SFT → GRPO Factual Error Rates (LLM-as-a-Judge, Qwen3.5-2B)",
        fontsize=12,
        fontweight="bold",
        pad=26,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor="#64748b", edgecolor="#1e293b", label="SFT Baseline"),
            Patch(facecolor="#0ea5e9", edgecolor="#1e293b", label="GRPO (KL-regularized)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=2,
        frameon=True,
    )

    fig.text(
        0.5,
        0.01,
        "Note: Sets A and B use different positions. Results are preliminary (n=50 per slice; McNemar p > 0.05). See EXPERIMENTS.md.",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH)
    print(f"Saved chart to {OUT_PATH}")


if __name__ == "__main__":
    main()
