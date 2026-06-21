"""SavePoint 모델 3단계 R² 고도화 — 다크 테마, final_model_performance.png"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_PATH = Path(__file__).resolve().parent / "final_model_performance.png"

STAGES = [
    ("1단계 (기본)\n전체 데이터 학습", 0.44),
    ("2단계 (고도화)\n유료 한정 + 피처 추가", 0.64),
    ("3단계 (최종)\n로그 변환 최적화", 0.91),
]

BG = "#1A1D24"
FG = "#E8EAED"
GRID = "#3D4450"
LINE = "#4DB8FF"  # 밝은 파란
POINT = "#7DD3FC"
ACCENT = "#38BDF8"


def main() -> None:
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    labels = [s[0] for s in STAGES]
    r2 = np.array([s[1] for s in STAGES], dtype=float)
    x = np.arange(len(STAGES))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    ax.fill_between(x, r2, alpha=0.15, color=LINE, zorder=1)
    ax.plot(
        x,
        r2,
        color=LINE,
        linewidth=2.8,
        marker="o",
        markersize=12,
        markerfacecolor=POINT,
        markeredgecolor=FG,
        markeredgewidth=1.2,
        zorder=3,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color=FG)
    ax.set_ylabel(r"$R^2$", fontsize=12, color=FG)
    ax.set_ylim(0, 1.02)
    ax.set_yticks(np.linspace(0, 1.0, 6))
    ax.tick_params(axis="y", colors=FG)
    ax.tick_params(axis="x", colors=FG)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(axis="y", color=GRID, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)

    ax.set_title(
        r"SavePoint 모델의 단계별 성능 고도화 ($R^2$)",
        fontsize=13,
        fontweight="bold",
        color=FG,
        pad=14,
    )

    for xi, yi in zip(x, r2):
        ax.text(
            xi,
            yi + 0.035,
            rf"$R^2={yi:.2f}$",
            ha="center",
            va="bottom",
            fontsize=10,
            color=ACCENT,
            fontweight="medium",
        )

    # 3단계 말풍선 강조
    ax.annotate(
        "최종 최적화 완료",
        xy=(x[-1], r2[-1]),
        xytext=(x[-1] - 0.55, r2[-1] - 0.22),
        fontsize=11,
        fontweight="bold",
        color=BG,
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor=ACCENT,
            edgecolor=POINT,
            linewidth=1.5,
        ),
        arrowprops=dict(
            arrowstyle="-|>",
            color=POINT,
            lw=1.5,
            connectionstyle="arc3,rad=-0.2",
        ),
        zorder=5,
    )

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"저장: {OUT_PATH}")


if __name__ == "__main__":
    main()
