"""피처 엔지니어링 전후 R² 비교 막대 그래프 → model_performance_comparison.png"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_PATH = Path(__file__).resolve().parent / "model_performance_comparison.png"

R2_BASELINE = 0.448
R2_IMPROVED = 0.503
COLOR_BASELINE = "#95A5A6"  # 회색
COLOR_IMPROVED = "#2980B9"  # 파란색 계열 (프로젝트 내 다른 시각화와 동일 톤)


def main() -> None:
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans", "sans-serif"]
    labels = ["Baseline\n(초기 모델)", "Improved\n(긍정 비율 추가 후)"]
    values = [R2_BASELINE, R2_IMPROVED]
    colors = [COLOR_BASELINE, COLOR_IMPROVED]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(labels))
    bars = ax.bar(x, values, width=0.55, color=colors, edgecolor="white", linewidth=1.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel(r"$R^2$", fontsize=11)
    ax.set_ylim(0, max(values) * 1.18)
    ax.set_title("Model Performance Improvement (R²)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)

    for bar, v in zip(bars, values):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h,
            rf"$R^2 = {v:.3f}$",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"저장: {OUT_PATH}")


if __name__ == "__main__":
    main()
