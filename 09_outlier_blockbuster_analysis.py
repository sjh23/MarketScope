"""
이상치 식별 - '대작 게임' 분석

요구사항
- 데이터: steam_final_analysis.csv 의 Estimated_Revenue (estimated_revenue) 사용
- 1행 2열 구성
    * 왼쪽 (Box Plot)            : estimated_revenue 분포. 수염 바깥의 점들이 곧 '대작 이상치'.
    * 오른쪽 (Cumulative Dist.)  : 매출 누적 분포. 상위 5% 지점을 수직선으로 표시.
- 분석 로직
    * 상위 5% 게임이 전체 매출 합계에서 차지하는 비중 출력
    * 상위 5%를 '대작 게임 이상치'로 규정하고, 제거 전/후 평균 매출 변화 출력
- 디자인
    * color='salmon' (이상치 강조용)
    * 로그 스케일을 쓰지 않고 원본 수치 그대로 사용해 압도적 스케일을 부각
- 저장: 09_이상치_대작게임_분석.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "steam_final_analysis.csv"
OUTPUT_PATH = BASE_DIR / "09_이상치_대작게임_분석.png"

TOP_QUANTILE = 0.95  # 상위 5%
OUTLIER_COLOR = "salmon"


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
            s = pd.to_numeric(df[col], errors="coerce")
            return s.dropna()
    raise KeyError("추정 매출 컬럼을 찾지 못했습니다. (후보: Estimated_Revenue / estimated_revenue)")


def _format_money(value: float, _pos: int | None = None) -> str:
    """원본 수치를 사람이 읽기 쉬운 단위로 변환 (B / M / K)."""
    abs_v = abs(value)
    if abs_v >= 1e9:
        return f"{value / 1e9:.1f}B"
    if abs_v >= 1e6:
        return f"{value / 1e6:.1f}M"
    if abs_v >= 1e3:
        return f"{value / 1e3:.0f}K"
    return f"{value:.0f}"


def _draw_boxplot(ax: plt.Axes, revenue: pd.Series) -> None:
    """원본 스케일 박스 플롯. 수염 바깥의 fliers 가 곧 '대작 이상치'."""
    bp = ax.boxplot(
        revenue.to_numpy(dtype=float),
        vert=True,
        widths=0.45,
        patch_artist=True,
        boxprops=dict(facecolor="#E8EEF7", edgecolor="#4A6FA5", linewidth=1.2),
        medianprops=dict(color="#1F3A6B", linewidth=1.8),
        whiskerprops=dict(color="#4A6FA5", linewidth=1.1),
        capprops=dict(color="#4A6FA5", linewidth=1.1),
        flierprops=dict(
            marker="o",
            markerfacecolor=OUTLIER_COLOR,
            markeredgecolor=OUTLIER_COLOR,
            markersize=4.0,
            alpha=0.55,
            linestyle="none",
        ),
    )
    # 박스 안에 가려진 fliers 갯수를 주석으로 표시
    n_fliers = sum(len(line.get_ydata()) for line in bp["fliers"])

    ax.set_title("Box Plot: estimated_revenue 분포\n(수염 바깥의 점 = 대작 이상치)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("estimated_revenue (원본 스케일)")
    ax.set_xticks([1])
    ax.set_xticklabels(["전체 게임"])
    ax.yaxis.set_major_formatter(FuncFormatter(_format_money))
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)

    # 상단에 최대값 / fliers 카운트 안내
    top = float(revenue.max())
    ax.annotate(
        f"최대값: {_format_money(top)}\n수염 밖 이상치: {n_fliers:,}개",
        xy=(1, top),
        xytext=(1.32, top * 0.92),
        fontsize=10,
        color="#B0413E",
        ha="left",
        va="top",
        arrowprops=dict(arrowstyle="-", color="#B0413E", lw=0.8),
    )


def _draw_cumulative(ax: plt.Axes, revenue: pd.Series, top_threshold: float) -> None:
    """누적 분포 곡선 + 상위 5% 지점 수직선."""
    sorted_rev = np.sort(revenue.to_numpy(dtype=float))
    cum_share = np.arange(1, len(sorted_rev) + 1) / len(sorted_rev) * 100.0  # 누적 게임 비율(%)

    ax.plot(sorted_rev, cum_share, color="#4A6FA5", linewidth=1.8, label="누적 분포 (CDF)")
    ax.axvline(top_threshold, color=OUTLIER_COLOR, linestyle="--", linewidth=1.8,
               label=f"상위 5% 경계: {_format_money(top_threshold)}")
    ax.axhline(95.0, color=OUTLIER_COLOR, linestyle=":", linewidth=1.0, alpha=0.6)

    # 상위 5% 영역 음영 처리 (이상치 강조)
    ax.axvspan(top_threshold, sorted_rev[-1], color=OUTLIER_COLOR, alpha=0.10)

    ax.set_title("Cumulative Distribution\n(원본 스케일 — 상위 5% 가 그래프 끝까지 길게 늘어짐)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("estimated_revenue (원본 스케일)")
    ax.set_ylabel("누적 게임 비율 (%)")
    ax.set_ylim(0, 102)
    ax.set_xlim(left=0.0)
    ax.xaxis.set_major_formatter(FuncFormatter(_format_money))
    ax.grid(color="#E6E6E6", linewidth=0.8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC")


def _print_analysis(revenue: pd.Series, top_threshold: float) -> dict[str, float]:
    """상위 5% 기여도 + 이상치 제거 전후 평균 매출 변화 출력."""
    total_sum = float(revenue.sum())
    top_mask = revenue >= top_threshold
    top_sum = float(revenue.loc[top_mask].sum())
    top_share = (top_sum / total_sum * 100.0) if total_sum > 0 else 0.0

    mean_before = float(revenue.mean())
    mean_after = float(revenue.loc[~top_mask].mean()) if (~top_mask).any() else 0.0
    median_before = float(revenue.median())
    median_after = float(revenue.loc[~top_mask].median()) if (~top_mask).any() else 0.0

    n_total = int(len(revenue))
    n_top = int(top_mask.sum())

    print("=== 이상치 식별 — '대작 게임' 분석 ===")
    print(f"입력 파일        : {CSV_PATH.name}")
    print(f"유효 표본 수     : {n_total:,} 개")
    print(f"상위 5% 경계값   : {top_threshold:,.0f}")
    print(f"상위 5% 게임 수  : {n_top:,} 개 ({n_top / n_total * 100:.2f}%)")
    print()
    print("[매출 합계 기여도]")
    print(f"  전체 매출 합계 : {total_sum:,.0f}")
    print(f"  상위 5% 합계   : {top_sum:,.0f}")
    print(f"  → 상위 5% 가 전체 매출의 {top_share:.2f}% 를 차지함 "
          f"(파레토 법칙을 능가하는 '대작 편중')")
    print()
    print("[이상치 제거 전/후 평균 매출 변화]")
    print(f"  평균(Before)   : {mean_before:,.0f}")
    print(f"  평균(After)    : {mean_after:,.0f}   "
          f"(감소율 {(1 - mean_after / mean_before) * 100:.2f}%)")
    print(f"  중앙값(Before) : {median_before:,.0f}")
    print(f"  중앙값(After)  : {median_after:,.0f}")
    print()
    print("⇒ 상위 5% 대작 게임이 평균값을 끌어올려 '인디 게임' 분석을 왜곡함.")
    print("   따라서 본 프로젝트에서는 상위 5% 를 '대작 게임 이상치'로 규정하고 제거.")

    return {
        "top_threshold": top_threshold,
        "top_share": top_share,
        "mean_before": mean_before,
        "mean_after": mean_after,
        "n_total": n_total,
        "n_top": n_top,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"입력 데이터 파일을 찾을 수 없습니다: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH, usecols=lambda c: c in {"Estimated_Revenue", "estimated_revenue", "추정 매출"},
                     low_memory=False)
    revenue = _pick_revenue_series(df)
    # 음수/무한대 방어: 매출은 0 이상만 의미가 있음.
    revenue = revenue.replace([np.inf, -np.inf], np.nan).dropna().clip(lower=0.0)

    top_threshold = float(revenue.quantile(TOP_QUANTILE))
    stats = _print_analysis(revenue, top_threshold)

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    _pick_korean_font()

    fig, (ax_box, ax_cum) = plt.subplots(1, 2, figsize=(14.5, 6.4), facecolor="#FFFFFF")
    for ax in (ax_box, ax_cum):
        ax.set_facecolor("#FFFFFF")
        for s in ax.spines.values():
            s.set_color("#B5B5B5")
            s.set_linewidth(0.9)

    _draw_boxplot(ax_box, revenue)
    _draw_cumulative(ax_cum, revenue, top_threshold)

    summary = (
        f"상위 5% 가 전체 매출의 {stats['top_share']:.1f}% 점유   |   "
        f"이상치 제거 전 평균: {_format_money(stats['mean_before'])}  →  "
        f"제거 후 평균: {_format_money(stats['mean_after'])}"
    )
    fig.suptitle("이상치 식별 — '대작 게임' 분석", fontsize=16, fontweight="bold", y=0.99)
    fig.text(0.5, 0.925, summary, ha="center", va="top", fontsize=11, color="#333333")

    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(OUTPUT_PATH, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"\n저장 완료: {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
