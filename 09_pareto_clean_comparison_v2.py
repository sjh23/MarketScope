"""
대작 게임 정제 전/후 비교 — 완성본 (Seaborn boxplot, B vs M 스케일 대비)

요구사항
- 좌우 모두 sns.boxplot 으로 동일 그래프 종류 사용 → 공정한 시각적 비교
- 데이터: estimated_revenue (USD 원본)
- 레이아웃: plt.subplots(1, 2, figsize=(16, 8))
- 두 그래프 사이에 검은색 수직 구분선
- Y축 스케일 마법:
    * 왼쪽 (Before, AAA 포함) : Billion(B) 단위 — 인디 게임이 바닥에 '한 줄'로 깔리는 모습 강조
    * 오른쪽 (After)          : Million(M) 단위 — 박스 형태 선명
- 색상: 왼쪽 darkgrey, 오른쪽 royalblue
- 오른쪽 상단 강조 텍스트 박스: '평균 매출: 7,911만$ → 425만$ (감소율 94.6%)'
- 한글 폰트(맑은 고딕/나눔고딕) + Pure White 배경 유지
- 저장: 09_대작게임_정제_비교_완성.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "steam_final_analysis.csv"
OUTPUT_PATH = BASE_DIR / "09_대작게임_정제_비교_완성.png"

TOP_QUANTILE = 0.95  # 상위 5%

# 좌(죽임) / 우(강조) 색상
COLOR_BEFORE = "darkgrey"
COLOR_BEFORE_EDGE = "#5A5A5A"
COLOR_AFTER = "royalblue"
COLOR_AFTER_EDGE = "#1F3A6B"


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


def _billion_fmt(value: float, _pos: int | None = None) -> str:
    return f"{value / 1e9:.0f} B"


def _million_fmt(value: float, _pos: int | None = None) -> str:
    return f"{value / 1e6:.0f} M"


def _strong_spines(ax: plt.Axes, color: str = "#222222", lw: float = 1.4) -> None:
    """4개 spine 모두 살려서 영역을 또렷이 구분."""
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(color)
        ax.spines[side].set_linewidth(lw)


def _count_box_fliers(data: np.ndarray) -> int:
    """Tukey 박스플롯 정의에 따른 수염 바깥 이상치 개수 (Q3 + 1.5*IQR 초과 또는 Q1 - 1.5*IQR 미만)."""
    if len(data) == 0:
        return 0
    q1, q3 = np.percentile(data, [25, 75])
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    lower = q1 - 1.5 * iqr
    return int(np.sum((data > upper) | (data < lower)))


def _draw_seaborn_box(
    ax: plt.Axes,
    data: np.ndarray,
    *,
    box_color: str,
    edge_color: str,
    title: str,
    title_color: str,
    xtick_label: str,
    y_formatter,
    y_label: str,
    y_limit: tuple[float, float] | None = None,
) -> dict[str, float]:
    df = pd.DataFrame({"group": [xtick_label] * len(data), "revenue": data})

    sns.boxplot(
        data=df,
        x="group",
        y="revenue",
        ax=ax,
        width=0.42,
        color=box_color,
        linewidth=1.4,
        showfliers=True,  # 좌우 모두 이상치 점을 명시적으로 표시 (대작 게임이 '빠져나가는' 모습)
        fliersize=3.5,
        flierprops=dict(
            marker="o",
            markerfacecolor=edge_color,
            markeredgecolor=edge_color,
            alpha=0.5,
        ),
    )

    # boxplot 의 line(중앙선/whisker/cap) 색을 edge_color 로 통일하여 강조
    for line in ax.lines:
        line.set_color(edge_color)

    ax.set_title(title, fontsize=15, fontweight="bold", color=title_color, pad=14)
    ax.set_xlabel("")
    ax.set_ylabel(y_label, fontsize=11)
    ax.yaxis.set_major_formatter(FuncFormatter(y_formatter))
    if y_limit is not None:
        ax.set_ylim(*y_limit)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8, zorder=0)
    _strong_spines(ax)

    return {
        "n": int(len(data)),
        "n_fliers": _count_box_fliers(data),
        "max": float(np.max(data)) if len(data) > 0 else 0.0,
        "mean": float(np.mean(data)) if len(data) > 0 else 0.0,
        "median": float(np.median(data)) if len(data) > 0 else 0.0,
    }


def _annotate_top_left_box(ax: plt.Axes, text: str, color: str) -> None:
    ax.text(
        0.04, 0.965, text,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=10, color=color,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFFFF",
                  edgecolor=color, linewidth=0.9, alpha=0.95),
        zorder=10,
    )


def _annotate_after_callout(ax: plt.Axes, mean_before: float, mean_after: float) -> None:
    man_before = mean_before / 10_000.0
    man_after = mean_after / 10_000.0
    reduction = (1.0 - mean_after / mean_before) * 100.0 if mean_before > 0 else 0.0

    msg = (
        f"평균 매출\n"
        f"{man_before:,.0f}만$  →  {man_after:,.0f}만$\n"
        f"(감소율 {reduction:.1f}%)"
    )
    ax.text(
        0.5, 0.97, msg,
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=13, fontweight="bold", color=COLOR_AFTER_EDGE,
        linespacing=1.5,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#E8EFFB",
                  edgecolor=COLOR_AFTER, linewidth=1.4),
        zorder=20,
    )


def _draw_center_divider(fig: plt.Figure, ax_left: plt.Axes, ax_right: plt.Axes) -> None:
    """두 subplot 사이에 검은색 수직 구분선을 figure 좌표로 그림."""
    fig.canvas.draw()  # subplot 위치 확정
    left_box = ax_left.get_position()
    right_box = ax_right.get_position()
    mid_x = (left_box.x1 + right_box.x0) / 2.0
    y_bottom = min(left_box.y0, right_box.y0)
    y_top = max(left_box.y1, right_box.y1)

    divider = Line2D(
        [mid_x, mid_x],
        [y_bottom, y_top],
        transform=fig.transFigure,
        color="black",
        linewidth=1.6,
        solid_capstyle="butt",
    )
    fig.add_artist(divider)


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

    threshold = float(revenue.quantile(TOP_QUANTILE))
    rev_before = revenue.to_numpy(dtype=float)
    rev_after = revenue[revenue < threshold].to_numpy(dtype=float)
    n_removed = len(rev_before) - len(rev_after)

    mean_before = float(np.mean(rev_before))
    mean_after = float(np.mean(rev_after)) if len(rev_after) > 0 else 0.0
    reduction_pct = (1.0 - mean_after / mean_before) * 100.0 if mean_before > 0 else 0.0

    # 주의: sns.set_style 은 font.family 를 덮어쓸 수 있으므로 한글 폰트 설정보다 먼저 호출.
    sns.set_style("white")
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["text.parse_math"] = False  # '$' 가 mathtext 로 해석되지 않도록 보호
    _pick_korean_font()

    fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(16, 8), facecolor="#FFFFFF")
    for ax in (ax_before, ax_after):
        ax.set_facecolor("#FFFFFF")

    # 왼쪽 — 정제 전 (Y축 Billion 단위, 회색 계열)
    stats_before = _draw_seaborn_box(
        ax_before, rev_before,
        box_color=COLOR_BEFORE, edge_color=COLOR_BEFORE_EDGE,
        title="정제 전 (AAA 포함)", title_color="#444444",
        xtick_label=f"전체 게임 (n={len(rev_before):,})",
        y_formatter=_billion_fmt,
        y_label="estimated_revenue (Billion USD)",
        y_limit=(-2e9, float(np.max(rev_before)) * 1.07),
    )
    ax_before.axhline(0, color="#888888", linewidth=0.8, alpha=0.6, zorder=1)
    _annotate_top_left_box(
        ax_before,
        f"Y축: Billion(10억$) 단위\n"
        f"최대값: {stats_before['max'] / 1e9:,.1f} B$\n"
        f"수염 밖 이상치(fliers): {stats_before['n_fliers']:,}개\n"
        f"→ 대작 게임이 점으로 줄지어 빠져나감",
        color="#444444",
    )

    # 오른쪽 — 정제 후 (Y축 Million 단위 자동 조정, royalblue)
    stats_after = _draw_seaborn_box(
        ax_after, rev_after,
        box_color=COLOR_AFTER, edge_color=COLOR_AFTER_EDGE,
        title="정제 후 (상위 5% 제거)", title_color=COLOR_AFTER_EDGE,
        xtick_label=f"인디 게임 (n={len(rev_after):,})",
        y_formatter=_million_fmt,
        y_label="estimated_revenue (Million USD)",
        y_limit=None,
    )
    _annotate_top_left_box(
        ax_after,
        f"Y축: Million(100만$) 단위 (자동 조정)\n"
        f"최대값: {stats_after['max'] / 1e6:,.1f} M$\n"
        f"수염 밖 이상치(fliers): {stats_after['n_fliers']:,}개\n"
        f"→ 인디 박스가 또렷, 자체 이상치도 보임",
        color=COLOR_AFTER_EDGE,
    )
    _annotate_after_callout(ax_after, mean_before, mean_after)

    # 전체 타이틀 + 부제
    fig.suptitle(
        "대작 게임 정제 전 / 후 비교 — 같은 종류 그래프(sns.boxplot)로 본 Billion → Million",
        fontsize=17, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.935,
        f"상위 5% 경계 {threshold / 1e6:,.1f} M$ 이상의 대작 {n_removed:,}개 제거   "
        f"|   평균 매출 감소율 {reduction_pct:.1f}%",
        ha="center", va="top", fontsize=11.5, color="#444444",
    )

    fig.tight_layout(rect=(0, 0.02, 1, 0.91))
    # subplot 좌표 확정 후 검은 수직 구분선 그리기 (tight_layout 이후가 정확)
    _draw_center_divider(fig, ax_before, ax_after)

    fig.savefig(OUTPUT_PATH, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # === 콘솔 요약 ===
    print("=== 정제 전 / 후 비교 — 완성본 (Seaborn boxplot) ===")
    print(f"입력 파일        : {CSV_PATH.name}")
    print(f"상위 5% 경계     : {threshold:,.0f} USD  ({threshold / 1e6:,.1f} M$)")
    print()
    print("[정제 전 — Y축 Billion]")
    print(f"  표본 수        : {stats_before['n']:,}")
    print(f"  최대값         : {stats_before['max']:,.0f}  ({stats_before['max'] / 1e9:.2f} B$)")
    print(f"  평균           : {stats_before['mean']:,.0f}  ({stats_before['mean'] / 10_000:,.0f}만 $)")
    print(f"  중앙값         : {stats_before['median']:,.0f}")
    print(f"  fliers         : {stats_before['n_fliers']:,} 개")
    print()
    print("[정제 후 — Y축 Million]")
    print(f"  표본 수        : {stats_after['n']:,} (제거 {n_removed:,})")
    print(f"  최대값         : {stats_after['max']:,.0f}  ({stats_after['max'] / 1e6:.2f} M$)")
    print(f"  평균           : {stats_after['mean']:,.0f}  ({stats_after['mean'] / 10_000:,.0f}만 $)")
    print(f"  중앙값         : {stats_after['median']:,.0f}")
    print(f"  fliers         : {stats_after['n_fliers']:,} 개")
    print()
    print(f"⇒ 평균 매출 {mean_before / 10_000:,.0f}만$  →  {mean_after / 10_000:,.0f}만$  "
          f"(감소율 {reduction_pct:.1f}%)")
    print(f"\n저장 완료: {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
