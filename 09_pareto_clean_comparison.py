"""
대작 게임 정제 전/후 비교 — 대조군 차트

요구사항
- 화면을 반으로 나눠 (1행 2열) '정제 전' vs '정제 후' 박스 플롯 대비
    * 왼쪽 (Before): 전체 데이터. Y축이 87B 까지 늘어나 대다수 데이터가 바닥에 깔리는 상태 유지
    * 오른쪽 (After) : 상위 5% 대작을 제거한 후. Y축 자동 조정으로 인디 게임 분포가 선명하게 보임
- 왼쪽 타이틀: "정제 전 (AAA 게임 포함)" (회색 계열로 죽임)
- 오른쪽 타이틀: "정제 후" (royalblue 로 강조)
- 오른쪽 상단에 '평균 매출: 7,9xx만 USD → 4xx만 USD' 변화 수치를 텍스트 박스로 크게 표시
- 한글 폰트 / Pure White 배경 / 연한 grid 유지
- 저장: 09_대작게임_정제_비교_대조군.png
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
OUTPUT_PATH = BASE_DIR / "09_대작게임_정제_비교_대조군.png"

TOP_QUANTILE = 0.95  # 상위 5%

# 색상 — 좌(죽임) / 우(강조)
COLOR_BEFORE_FACE = "#E8E8E8"
COLOR_BEFORE_EDGE = "#9E9E9E"
COLOR_BEFORE_FLIER = "#9E9E9E"

COLOR_AFTER_FACE = "#D4DFF3"
COLOR_AFTER_EDGE = "royalblue"
COLOR_AFTER_FLIER = "royalblue"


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
    raise KeyError("추정 매출 컬럼을 찾지 못했습니다.")


def _format_money_unit(value: float) -> str:
    """원본 수치를 B / M / K 단위로."""
    abs_v = abs(value)
    if abs_v >= 1e9:
        return f"{value / 1e9:.2f}B"
    if abs_v >= 1e6:
        return f"{value / 1e6:.1f}M"
    if abs_v >= 1e3:
        return f"{value / 1e3:.0f}K"
    return f"{value:.0f}"


def _format_money_kr(value: float) -> str:
    """원본 수치를 한국식 '만 USD' 단위로 (사용자 요청 포맷)."""
    man = value / 10_000.0
    if abs(man) >= 1_000:
        return f"{man:,.0f}만 USD"
    return f"{man:,.0f}만 USD"


def _y_formatter(value: float, _pos: int | None = None) -> str:
    return _format_money_unit(value)


def _clean_spines(ax: plt.Axes, edge_color: str = "#CCCCCC") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(edge_color)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_color(edge_color)
    ax.spines["bottom"].set_linewidth(0.9)


def _draw_box(
    ax: plt.Axes,
    data: np.ndarray,
    *,
    title: str,
    title_color: str,
    face: str,
    edge: str,
    flier: str,
    xtick_label: str,
) -> dict[str, float]:
    bp = ax.boxplot(
        data,
        vert=True,
        widths=0.45,
        patch_artist=True,
        boxprops=dict(facecolor=face, edgecolor=edge, linewidth=1.2),
        medianprops=dict(color=edge, linewidth=1.8),
        whiskerprops=dict(color=edge, linewidth=1.1),
        capprops=dict(color=edge, linewidth=1.1),
        flierprops=dict(
            marker="o",
            markerfacecolor=flier,
            markeredgecolor=flier,
            markersize=3.5,
            alpha=0.45,
            linestyle="none",
        ),
    )

    n_fliers = sum(len(line.get_ydata()) for line in bp["fliers"])
    ax.set_title(title, fontsize=14, fontweight="bold", color=title_color, pad=12)
    ax.set_xticks([1])
    ax.set_xticklabels([xtick_label], fontsize=11)
    ax.set_ylabel("estimated_revenue (USD, 원본 스케일)", fontsize=11)
    ax.yaxis.set_major_formatter(FuncFormatter(_y_formatter))
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8, zorder=0)
    _clean_spines(ax)

    return {
        "n": int(len(data)),
        "n_fliers": int(n_fliers),
        "max": float(np.max(data)) if len(data) > 0 else 0.0,
        "mean": float(np.mean(data)) if len(data) > 0 else 0.0,
        "median": float(np.median(data)) if len(data) > 0 else 0.0,
    }


def _annotate_axis_top_left(ax: plt.Axes, text: str, color: str) -> None:
    """그래프 좌측 상단에 보조 설명 텍스트(축 좌표 0~1)."""
    ax.text(
        0.03, 0.97, text,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=10, color=color,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFFFF", edgecolor=color, linewidth=0.8, alpha=0.95),
    )


def _annotate_after_callout(ax: plt.Axes, mean_before: float, mean_after: float) -> None:
    """오른쪽(After) 그래프 상단에 평균 매출 변화 강조 텍스트."""
    reduction = (1.0 - mean_after / mean_before) * 100.0 if mean_before > 0 else 0.0
    msg = (
        f"평균 매출\n"
        f"{_format_money_kr(mean_before)}  →  {_format_money_kr(mean_after)}\n"
        f"(감소율 {reduction:.1f}%)"
    )
    ax.text(
        0.5, 0.985, msg,
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=12, fontweight="bold", color="#1F3A6B",
        linespacing=1.5,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#E8EFFB",
                  edgecolor="royalblue", linewidth=1.2),
        zorder=10,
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
    revenue = (
        _pick_revenue_series(df)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .clip(lower=0.0)
    )

    # 상위 5% 경계 계산 후 정제 전/후 데이터 분리
    threshold = float(revenue.quantile(TOP_QUANTILE))
    rev_before = revenue.to_numpy(dtype=float)
    rev_after = revenue[revenue < threshold].to_numpy(dtype=float)
    n_removed = len(rev_before) - len(rev_after)

    mean_before = float(np.mean(rev_before))
    mean_after = float(np.mean(rev_after)) if len(rev_after) > 0 else 0.0
    reduction_pct = (1.0 - mean_after / mean_before) * 100.0 if mean_before > 0 else 0.0

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["text.parse_math"] = False  # '$' 등이 mathtext 로 해석되지 않도록 보호
    _pick_korean_font()

    fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(13.5, 7.4), facecolor="#FFFFFF")
    for ax in (ax_before, ax_after):
        ax.set_facecolor("#FFFFFF")

    # 왼쪽: 정제 전 (회색 계열로 죽임)
    stats_before = _draw_box(
        ax_before, rev_before,
        title="정제 전 (AAA 게임 포함)",
        title_color="#666666",
        face=COLOR_BEFORE_FACE,
        edge=COLOR_BEFORE_EDGE,
        flier=COLOR_BEFORE_FLIER,
        xtick_label=f"전체 게임 (n={len(rev_before):,})",
    )
    _annotate_axis_top_left(
        ax_before,
        f"Y축 최대치: {_format_money_unit(stats_before['max'])}\n"
        f"수염 밖 이상치: {stats_before['n_fliers']:,}개\n"
        f"→ 대다수 게임이 바닥에 깔림",
        color="#666666",
    )

    # 오른쪽: 정제 후 (royalblue 강조)
    stats_after = _draw_box(
        ax_after, rev_after,
        title="정제 후 (상위 5% 대작 제거)",
        title_color="royalblue",
        face=COLOR_AFTER_FACE,
        edge=COLOR_AFTER_EDGE,
        flier=COLOR_AFTER_FLIER,
        xtick_label=f"인디 게임 그룹 (n={len(rev_after):,})",
    )
    _annotate_axis_top_left(
        ax_after,
        f"제거된 대작 수: {n_removed:,}개\n"
        f"Y축 자동 재조정\n"
        f"→ 인디 게임 분포가 선명해짐",
        color="royalblue",
    )
    _annotate_after_callout(ax_after, mean_before, mean_after)

    # 전체 타이틀 + 부제
    fig.suptitle(
        "대작 게임 정제 전 / 후 비교 — Y축 스케일이 모든 것을 말한다",
        fontsize=16.5, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.935,
        f"상위 5% 경계 {_format_money_unit(threshold)} USD 이상 제거   "
        f"|   평균 감소율 {reduction_pct:.1f}%",
        ha="center", va="top", fontsize=11, color="#444444",
    )

    fig.tight_layout(rect=(0, 0.02, 1, 0.91))
    fig.savefig(OUTPUT_PATH, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # === 콘솔 요약 ===
    print("=== 정제 전 / 후 비교 — 대조군 분석 ===")
    print(f"입력 파일        : {CSV_PATH.name}")
    print(f"상위 5% 경계     : {threshold:,.0f} USD  ({_format_money_unit(threshold)})")
    print()
    print("[정제 전]")
    print(f"  표본 수        : {stats_before['n']:,} 개")
    print(f"  최대값         : {stats_before['max']:,.0f}  ({_format_money_unit(stats_before['max'])})")
    print(f"  평균           : {stats_before['mean']:,.0f}  ({_format_money_kr(stats_before['mean'])})")
    print(f"  중앙값         : {stats_before['median']:,.0f}")
    print(f"  수염 밖 이상치 : {stats_before['n_fliers']:,} 개")
    print()
    print("[정제 후]")
    print(f"  표본 수        : {stats_after['n']:,} 개 (제거 {n_removed:,} 개)")
    print(f"  최대값         : {stats_after['max']:,.0f}  ({_format_money_unit(stats_after['max'])})")
    print(f"  평균           : {stats_after['mean']:,.0f}  ({_format_money_kr(stats_after['mean'])})")
    print(f"  중앙값         : {stats_after['median']:,.0f}")
    print()
    print(f"⇒ 평균 매출 {_format_money_kr(mean_before)} → {_format_money_kr(mean_after)} "
          f"(감소율 {reduction_pct:.1f}%)")
    print(f"\n저장 완료: {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
