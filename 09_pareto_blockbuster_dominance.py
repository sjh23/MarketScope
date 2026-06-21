"""
대작 게임 시장 독점력 — 파레토 차트

요구사항
- 데이터: steam_final_analysis.csv 의 Estimated_Revenue
- 데이터 가공:
    * 매출 순으로 정렬 후 상위 5% / 나머지 95% 두 그룹으로 분할
    * 각 그룹의 전체 매출 합계 대비 비중(%) 계산
- 그래프 구성:
    * 막대 그래프 : 두 그룹의 매출 비중 비교 (좌측 Y축)
    * 누적 선 그래프(Overlay) : 누적 매출 비중이 상위 5%에서 얼마나 급격히 100%에 도달하는지 (우측 Y축)
- 직관적 요소:
    * 상위 5% 막대 위에 '매출 점유율 94.x%' 강조 텍스트
    * 나머지 95% 막대는 작게 그려져 시각적 대비
- 디자인:
    * 상위 5% : crimson, 나머지 : lightgrey
- 저장: 09_대작게임_독점력_파레토.png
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
OUTPUT_PATH = BASE_DIR / "09_대작게임_독점력_파레토.png"

TOP_QUANTILE = 0.95  # 상위 5%
COLOR_TOP = "crimson"
COLOR_REST = "lightgrey"
COLOR_CUMUL = "#1F3A6B"


def _pick_korean_font() -> None:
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


def _compute_pareto_groups(revenue: pd.Series) -> dict[str, float]:
    """매출을 내림차순 정렬 후 상위 5% / 나머지 95% 의 비중을 계산."""
    sorted_rev = revenue.sort_values(ascending=False).reset_index(drop=True)
    n_total = int(len(sorted_rev))
    n_top = max(1, int(np.ceil(n_total * (1.0 - TOP_QUANTILE))))

    total_sum = float(sorted_rev.sum())
    top_sum = float(sorted_rev.iloc[:n_top].sum())
    rest_sum = total_sum - top_sum

    return {
        "n_total": n_total,
        "n_top": n_top,
        "n_rest": n_total - n_top,
        "total_sum": total_sum,
        "top_sum": top_sum,
        "rest_sum": rest_sum,
        "top_share": top_sum / total_sum * 100.0,
        "rest_share": rest_sum / total_sum * 100.0,
    }


def _print_summary(stats: dict[str, float]) -> None:
    print("=== 대작 게임 시장 독점력 — 파레토 분석 ===")
    print(f"입력 파일        : {CSV_PATH.name}")
    print(f"유효 표본 수     : {int(stats['n_total']):,} 개")
    print()
    print("[그룹별 매출 비중]")
    print(f"  상위 5%        : {int(stats['n_top']):,} 개  |  매출 합계 {stats['top_sum']:,.0f}  |  점유율 {stats['top_share']:.2f}%")
    print(f"  나머지 95%     : {int(stats['n_rest']):,} 개  |  매출 합계 {stats['rest_sum']:,.0f}  |  점유율 {stats['rest_share']:.2f}%")
    print()
    print(f"⇒ 상위 5% 대작 게임이 전체 시장 매출의 {stats['top_share']:.1f}% 를 독점.")
    print(f"  나머지 95% 게임 전체가 단 {stats['rest_share']:.1f}% 만 차지 → 극단적 시장 편중.")


def _draw_pareto(ax_bar: plt.Axes, stats: dict[str, float]) -> None:
    labels = [f"상위 5%\n({int(stats['n_top']):,}개)", f"나머지 95%\n({int(stats['n_rest']):,}개)"]
    shares = [stats["top_share"], stats["rest_share"]]
    cumulative = np.cumsum(shares)  # [top_share, 100.0]
    x_pos = np.arange(len(labels))

    bars = ax_bar.bar(
        x_pos,
        shares,
        color=[COLOR_TOP, COLOR_REST],
        edgecolor=["#7A0E1F", "#9E9E9E"],
        linewidth=1.0,
        width=0.55,
        zorder=3,
    )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(labels, fontsize=11)
    ax_bar.set_ylabel("매출 비중 (%)", fontsize=11)
    ax_bar.set_ylim(0, 110)
    ax_bar.set_yticks([0, 20, 40, 60, 80, 100])
    ax_bar.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{v:.0f}%"))
    ax_bar.grid(axis="y", color="#E6E6E6", linewidth=0.8, zorder=0)
    for s in ax_bar.spines.values():
        s.set_color("#B5B5B5")
        s.set_linewidth(0.9)

    # 상위 5% 막대 위에 강조 텍스트 박스
    top_bar = bars[0]
    ax_bar.annotate(
        f"매출 점유율 {stats['top_share']:.1f}%",
        xy=(top_bar.get_x() + top_bar.get_width() / 2, top_bar.get_height()),
        xytext=(top_bar.get_x() + top_bar.get_width() / 2, top_bar.get_height() + 4.5),
        ha="center",
        va="bottom",
        fontsize=14,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=COLOR_TOP, edgecolor="#7A0E1F", linewidth=1.2),
        zorder=5,
    )

    # 나머지 95% 막대 위에 점유율 텍스트 (작게)
    rest_bar = bars[1]
    ax_bar.text(
        rest_bar.get_x() + rest_bar.get_width() / 2,
        rest_bar.get_height() + 1.8,
        f"단 {stats['rest_share']:.1f}%",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        color="#555555",
        zorder=5,
    )

    # 누적 선 그래프 (우측 Y축 overlay)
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
        label="누적 매출 비중",
    )
    ax_line.set_ylabel("누적 매출 비중 (%)", fontsize=11, color=COLOR_CUMUL)
    ax_line.set_ylim(0, 110)
    ax_line.set_yticks([0, 20, 40, 60, 80, 100])
    ax_line.tick_params(axis="y", colors=COLOR_CUMUL)
    ax_line.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{v:.0f}%"))
    for s in ax_line.spines.values():
        s.set_color("#B5B5B5")
        s.set_linewidth(0.9)

    # 누적 라인의 각 포인트에 값 표기
    for xi, ci in zip(x_pos, cumulative):
        ax_line.annotate(
            f"{ci:.1f}%",
            xy=(xi, ci),
            xytext=(10, -2),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            color=COLOR_CUMUL,
            zorder=6,
        )

    # 80% 파레토 기준선 — 상위 5% 가 이미 이를 한참 초과한다는 점을 시각화
    ax_line.axhline(80.0, color="#888888", linestyle="--", linewidth=1.0, alpha=0.7, zorder=1)
    ax_line.text(
        len(x_pos) - 0.5,
        80.0,
        "  파레토 80% 기준선",
        fontsize=9,
        color="#666666",
        va="bottom",
        ha="right",
    )

    # 범례
    legend_handles = [
        mpatches.Patch(facecolor=COLOR_TOP, edgecolor="#7A0E1F", label=f"상위 5% (대작 게임 · {int(stats['n_top']):,}개)"),
        mpatches.Patch(facecolor=COLOR_REST, edgecolor="#9E9E9E", label=f"나머지 95% ({int(stats['n_rest']):,}개)"),
        plt.Line2D([0], [0], color=COLOR_CUMUL, marker="o", markerfacecolor="white",
                   markeredgecolor=COLOR_CUMUL, markersize=8, linewidth=2.0, label="누적 매출 비중"),
    ]
    ax_bar.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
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

    stats = _compute_pareto_groups(revenue)
    _print_summary(stats)

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    _pick_korean_font()

    fig, ax_bar = plt.subplots(figsize=(10.5, 7.0), facecolor="#FFFFFF")
    ax_bar.set_facecolor("#FFFFFF")

    _draw_pareto(ax_bar, stats)

    fig.suptitle("대작 게임의 시장 독점력 — 파레토 차트", fontsize=16, fontweight="bold", y=0.99)
    fig.text(
        0.5, 0.935,
        f"상위 5% ({int(stats['n_top']):,}개) 가 전체 매출의 {stats['top_share']:.1f}% 독점   "
        f"|   나머지 95% ({int(stats['n_rest']):,}개) 는 단 {stats['rest_share']:.1f}%",
        ha="center", va="top", fontsize=11, color="#333333",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(OUTPUT_PATH, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"\n저장 완료: {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
