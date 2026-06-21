"""
대작 게임 시장 독점력 — 파레토 차트 (슬림 버전)

요구사항
- 09_pareto_blockbuster_final.py 의 데이터/색상/폰트/수치를 그대로 계승
- 막대 너비를 좁히고(width=0.32) 그룹 간 간격을 넓혀(group gap 1.6) 시각적 구분 강화
- '매출 점유율 94.9%' / '단 5.1%' 라벨은 좁아진 막대 중앙에 정확히 배치
- 저장: 09_대작게임_독점력_파레토_슬림.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "steam_final_analysis.csv"
OUTPUT_PATH = BASE_DIR / "09_대작게임_독점력_파레토_슬림.png"

TOP_QUANTILE = 0.95  # 상위 5%
COLOR_TOP = "crimson"
COLOR_REST = "royalblue"
COLOR_CUMUL = "#1F3A6B"

# 슬림 레이아웃 파라미터
BAR_WIDTH = 0.32        # 막대 두께 (요청: 0.4 이하)
GROUP_GAP = 1.6         # 그룹 간 X축 거리 (기본 1.0 보다 넓혀 그룹을 확연히 분리)


def _pick_korean_font() -> None:
    """이전 차트들과 동일한 한글 폰트 우선 순위를 사용."""
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False


def _pick_revenue_series(df: pd.DataFrame) -> pd.Series:
    for col in ["Estimated_Revenue", "estimated_revenue", "추정 매출"]:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").dropna()
    raise KeyError("추정 매출 컬럼을 찾지 못했습니다. (후보: Estimated_Revenue / estimated_revenue)")


def _format_money(value: float) -> str:
    """원본 수치를 사람이 읽기 쉬운 단위로 (B / M / K)."""
    abs_v = abs(value)
    if abs_v >= 1e9:
        return f"{value / 1e9:.2f}B"
    if abs_v >= 1e6:
        return f"{value / 1e6:.1f}M"
    if abs_v >= 1e3:
        return f"{value / 1e3:.0f}K"
    return f"{value:.0f}"


def _compute_stats(revenue: pd.Series) -> dict[str, float]:
    """상위 5% / 나머지 95% 그룹 비중 + 정제 전/후 평균 매출 변화."""
    sorted_rev = revenue.sort_values(ascending=False).reset_index(drop=True)
    n_total = int(len(sorted_rev))
    n_top = max(1, int(np.ceil(n_total * (1.0 - TOP_QUANTILE))))

    total_sum = float(sorted_rev.sum())
    top_sum = float(sorted_rev.iloc[:n_top].sum())
    rest_sum = total_sum - top_sum

    mean_before = float(sorted_rev.mean())
    mean_after = float(sorted_rev.iloc[n_top:].mean()) if n_top < n_total else 0.0

    return {
        "n_total": n_total,
        "n_top": n_top,
        "n_rest": n_total - n_top,
        "total_sum": total_sum,
        "top_sum": top_sum,
        "rest_sum": rest_sum,
        "top_share": top_sum / total_sum * 100.0,
        "rest_share": rest_sum / total_sum * 100.0,
        "mean_before": mean_before,
        "mean_after": mean_after,
        "mean_reduction_pct": (1.0 - mean_after / mean_before) * 100.0 if mean_before > 0 else 0.0,
    }


def _print_summary(stats: dict[str, float]) -> None:
    print("=== 대작 게임 시장 독점력 — 파레토 분석 (슬림) ===")
    print(f"입력 파일        : {CSV_PATH.name}")
    print(f"유효 표본 수     : {int(stats['n_total']):,} 개")
    print()
    print("[그룹별 매출 비중]")
    print(f"  상위 5%        : n={int(stats['n_top']):,}  |  점유율 {stats['top_share']:.2f}%")
    print(f"  나머지 95%     : n={int(stats['n_rest']):,}  |  점유율 {stats['rest_share']:.2f}%")
    print()
    print("[정제 전/후 평균 매출 변화]")
    print(f"  정제 전 평균   : {_format_money(stats['mean_before'])}  ({stats['mean_before']:,.0f})")
    print(f"  정제 후 평균   : {_format_money(stats['mean_after'])}  ({stats['mean_after']:,.0f})")
    print(f"  감소율         : {stats['mean_reduction_pct']:.2f}%")
    print()
    print(f"⇒ 상위 5% 대작이 매출의 {stats['top_share']:.1f}% 를 독점, 평균값을 {stats['mean_reduction_pct']:.1f}% 왜곡")
    print(f"[레이아웃] bar width = {BAR_WIDTH}, group gap = {GROUP_GAP}")


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.spines["bottom"].set_linewidth(0.9)


def _draw_pareto(ax_bar: plt.Axes, stats: dict[str, float]) -> None:
    labels = [
        f"상위 5% — 대작 게임\n(n={int(stats['n_top']):,})",
        f"나머지 95% — 인디 게임\n(n={int(stats['n_rest']):,})",
    ]
    shares = [stats["top_share"], stats["rest_share"]]
    cumulative = np.cumsum(shares)
    x_pos = np.array([0.0, GROUP_GAP])  # 그룹 간 간격을 넓힌 X 좌표

    bars = ax_bar.bar(
        x_pos,
        shares,
        color=[COLOR_TOP, COLOR_REST],
        edgecolor=["#7A0E1F", "#2F4A8F"],
        linewidth=1.0,
        width=BAR_WIDTH,
        zorder=3,
    )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(labels, fontsize=11)
    ax_bar.set_xlim(-0.65, GROUP_GAP + 0.65)  # 좌우 여백을 막대 너비에 맞춰 조정
    ax_bar.set_ylabel("매출 비중 (%)", fontsize=11)
    ax_bar.set_ylim(0, 118)
    ax_bar.set_yticks([0, 20, 40, 60, 80, 100])
    ax_bar.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{v:.0f}%"))
    ax_bar.grid(axis="y", color="#E6E6E6", linewidth=0.8, zorder=0)
    _clean_spines(ax_bar)

    # 상위 5% — 좁아진 막대 중앙에 라벨 정확 배치
    top_bar = bars[0]
    top_center_x = top_bar.get_x() + top_bar.get_width() / 2
    ax_bar.text(
        top_center_x,
        top_bar.get_height() + 4.5,
        f"매출 점유율 {stats['top_share']:.1f}%",
        ha="center", va="bottom",
        fontsize=15, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=COLOR_TOP, edgecolor="#7A0E1F", linewidth=1.2),
        zorder=5,
    )

    # 나머지 95% — 동일하게 막대 중앙에 라벨 배치
    rest_bar = bars[1]
    rest_center_x = rest_bar.get_x() + rest_bar.get_width() / 2
    ax_bar.text(
        rest_center_x,
        rest_bar.get_height() + 4.5,
        f"단 {stats['rest_share']:.1f}%",
        ha="center", va="bottom",
        fontsize=14, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=COLOR_REST, edgecolor="#2F4A8F", linewidth=1.1),
        zorder=5,
    )

    # 누적 매출 비중 — 우측 Y축 overlay (새 x_pos 에 맞춰 그림)
    ax_line = ax_bar.twinx()
    ax_line.plot(
        x_pos,
        cumulative,
        marker="o",
        markersize=10,
        linewidth=2.4,
        color=COLOR_CUMUL,
        markerfacecolor="white",
        markeredgecolor=COLOR_CUMUL,
        markeredgewidth=2.0,
        zorder=4,
    )
    ax_line.set_ylabel("누적 매출 비중 (%)", fontsize=11, color=COLOR_CUMUL)
    ax_line.set_ylim(0, 118)
    ax_line.set_yticks([0, 20, 40, 60, 80, 100])
    ax_line.tick_params(axis="y", colors=COLOR_CUMUL)
    ax_line.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{v:.0f}%"))
    ax_line.spines["top"].set_visible(False)
    ax_line.spines["left"].set_visible(False)
    ax_line.spines["right"].set_color("#CCCCCC")
    ax_line.spines["right"].set_linewidth(0.9)
    ax_line.spines["bottom"].set_visible(False)

    for xi, ci in zip(x_pos, cumulative):
        ax_line.annotate(
            f"{ci:.1f}%",
            xy=(xi, ci),
            xytext=(12, -4),
            textcoords="offset points",
            fontsize=10, fontweight="bold", color=COLOR_CUMUL,
            zorder=6,
        )

    # 80% 파레토 기준선
    ax_line.axhline(80.0, color="#888888", linestyle="--", linewidth=1.0, alpha=0.7, zorder=1)
    ax_line.text(
        GROUP_GAP + 0.6, 80.4,
        "파레토 80% 기준선",
        fontsize=9, color="#666666", va="bottom", ha="right",
    )

    legend_handles = [
        mpatches.Patch(facecolor=COLOR_TOP, edgecolor="#7A0E1F",
                       label=f"상위 5% — 대작 게임 (n={int(stats['n_top']):,})"),
        mpatches.Patch(facecolor=COLOR_REST, edgecolor="#2F4A8F",
                       label=f"나머지 95% — 인디 게임 (n={int(stats['n_rest']):,})"),
        plt.Line2D([0], [0], color=COLOR_CUMUL, marker="o", markerfacecolor="white",
                   markeredgecolor=COLOR_CUMUL, markersize=8, linewidth=2.0,
                   label="누적 매출 비중"),
    ]
    ax_bar.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        frameon=False,
        fontsize=10,
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"입력 데이터 파일을 찾을 수 없습니다: {CSV_PATH}")

    df = pd.read_csv(
        CSV_PATH,
        usecols=lambda c: c in {"Estimated_Revenue", "estimated_revenue", "추정 매출"},
        low_memory=False,
    )
    revenue = _pick_revenue_series(df).replace([np.inf, -np.inf], np.nan).dropna().clip(lower=0.0)

    stats = _compute_stats(revenue)
    _print_summary(stats)

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["text.parse_math"] = False
    _pick_korean_font()

    fig, ax_bar = plt.subplots(figsize=(11.0, 7.6), facecolor="#FFFFFF")
    ax_bar.set_facecolor("#FFFFFF")

    _draw_pareto(ax_bar, stats)

    fig.suptitle("대작 게임의 시장 독점력 — 파레토 차트 (Slim)", fontsize=17, fontweight="bold", y=0.985)
    mean_text = (
        f"정제 전 평균 매출 {_format_money(stats['mean_before'])} USD  →  "
        f"정제 후 평균 매출 {_format_money(stats['mean_after'])} USD   "
        f"(감소율 {stats['mean_reduction_pct']:.1f}%)"
    )
    fig.text(
        0.5, 0.935, mean_text,
        ha="center", va="top",
        fontsize=12, fontweight="bold", color="#7A0E1F",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FDECEC", edgecolor="#E5B8B8", linewidth=0.9),
    )

    fig.tight_layout(rect=(0, 0.04, 1, 0.90))
    fig.savefig(OUTPUT_PATH, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"\n저장 완료: {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
