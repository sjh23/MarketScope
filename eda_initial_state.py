"""
인디 게임 리스크 관리 프로젝트 — 데이터 초기 상태 분석(EDA)

교수님 피드백 반영 사항
- 모든 그래프 배경: 흰색(White)
- 격자(Grid): 최소화(필요한 경우만 아주 옅게)
- 시각화 1: missingno(matrix/bar)로 결측치 표시(특히 장르/가격 등 핵심 피처 강조)
- 시각화 2: '매출' 히스토그램으로 강한 왜도(스큐)와 log1p 필요성 시각적 증명
- 시각화 3: '리뷰 수' 박스플롯으로 AAA 아웃라이어로 인한 "찌그러짐" 보여주기
- 가독성: 막대 너비 줄이기(rwidth), 폰트 크기 키우기
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator
try:
    import seaborn as sns

    _HAS_SEABORN = True
except Exception:
    sns = None  # type: ignore[assignment]
    _HAS_SEABORN = False

try:
    import missingno as msno
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "missingno가 설치되어 있지 않습니다. 먼저 아래를 실행하세요:\n"
        "  pip install missingno\n"
        f"(원인: {e})"
    )


DEFAULT_DATA = "steam_final_analysis.csv"
DEFAULT_RANDOM_SEED = 42


def _first_existing_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    cols = set(df.columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def _setup_style(font_scale: float = 1.25) -> None:
    # 발표용: 글씨 키우고, 배경은 무조건 white
    preferred_fonts = [
        "Malgun Gothic",  # Windows
        "Apple SD Gothic Neo",  # macOS
        "NanumGothic",  # common Korean font
        "Noto Sans CJK KR",
        "Noto Sans KR",
        "DejaVu Sans",
    ]
    # 설치된 폰트 중 실제 사용 가능한 첫 후보를 선택(Windows에서 Arial로 떨어지는 현상 방지)
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred_fonts if f.lower() in installed), None)
    # Seaborn 테마가 폰트 설정을 덮어쓰는 경우가 있어,
    # 테마 적용 후 최종적으로 폰트를 강제한다.
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"

    # Seaborn이 있으면 context로 폰트/굵기 등을 발표용으로 키움.
    # 없으면 Matplotlib 기본에서 sizes만 보강.
    if _HAS_SEABORN:
        sns.set_theme(style="white", context="talk", font_scale=font_scale)  # type: ignore[union-attr]
    else:
        plt.rcParams["axes.titlesize"] = 16 * font_scale
        plt.rcParams["axes.labelsize"] = 14 * font_scale
        plt.rcParams["xtick.labelsize"] = 12 * font_scale
        plt.rcParams["ytick.labelsize"] = 12 * font_scale

    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = "sans-serif"


def _minimal_axes(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#9a9a9a")
    ax.tick_params(colors="#222222")

    # 격자는 최소화: 아예 끄거나 아주 옅게
    if grid_axis is None:
        ax.grid(False)
    else:
        # 예시처럼 점선/옅은 격자
        ax.grid(True, axis=grid_axis, alpha=0.25, linestyle=":", linewidth=0.9, color="#9aa3ad")
    ax.set_axisbelow(True)


def _add_title_band(ax: plt.Axes, title: str) -> None:
    # 예시처럼 상단에 연한 밴드 + 굵은 제목
    ax.set_title(f"〈{title}〉", fontsize=18, fontweight="bold", pad=20, color="#2b2b2b")


def _gradient_barh(ax: plt.Axes, left: float, bottom: float, width: float, height: float, c0: str, c1: str) -> None:
    # 간단한 수평 그라데이션(예시의 막대 느낌)
    cmap = LinearSegmentedColormap.from_list("bargrad", [c0, c1])
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(
        grad,
        extent=(left, left + width, bottom, bottom + height),
        cmap=cmap,
        aspect="auto",
        zorder=2,
        interpolation="bicubic",
        clip_on=True,
    )
    # 테두리를 아주 얇게(깔끔)
    ax.add_patch(
        Rectangle(
            (left, bottom),
            width,
            height,
            facecolor="none",
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
    )


def _apply_hist_style(ax: plt.Axes) -> None:
    _minimal_axes(ax, grid_axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))


def _apply_box_style(ax: plt.Axes) -> None:
    _minimal_axes(ax, grid_axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _thousands_k_m_formatter(x: float, _pos: int) -> str:
    ax = abs(x)
    if ax >= 1e9:
        return f"{x/1e9:.1f}B"
    if ax >= 1e6:
        return f"{x/1e6:.1f}M"
    if ax >= 1e3:
        return f"{x/1e3:.1f}K"
    return f"{x:.0f}"


def _pct_formatter(x: float, _pos: int) -> str:
    return f"{x:.0f}%"


def _bar_missingness_percent(df: pd.DataFrame, cols: list[str], out_path: Path) -> None:
    miss_pct = (df[cols].isna().mean() * 100).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(12.8, 5.4), facecolor="white")
    x = np.arange(len(miss_pct))
    bars = ax.bar(x, miss_pct.values, color="#5e82b1", width=0.55, edgecolor="white", linewidth=0.8)

    _minimal_axes(ax, grid_axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("핵심 피처 결측치 비율(%) — 장르/가격 등", fontweight="bold", pad=12, color="#2b2b2b")
    ax.set_ylabel("Missing (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(miss_pct.index, rotation=0, fontsize=13)
    ax.yaxis.set_major_formatter(FuncFormatter(_pct_formatter))
    ax.set_ylim(0, max(5.0, float(miss_pct.max()) * 1.25))

    for b, v in zip(bars, miss_pct.values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            float(v) + ax.get_ylim()[1] * 0.02,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
            color="#1f4e79",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _read_data(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {data_path}")
    return pd.read_csv(data_path, low_memory=False)


def _sample_rows_for_plot(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if max_rows <= 0 or len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=seed)


def viz_missingness(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    key_cols = [
        _first_existing_column(df, ["genres", "genre"]),
        _first_existing_column(df, ["Effective_Price", "effective_price", "discounted_price", "original_price", "price"]),
        _first_existing_column(df, ["Estimated_Revenue", "revenue", "매출"]),
        _first_existing_column(df, ["overall_review_count", "review_count", "reviews", "리뷰 수"]),
        _first_existing_column(df, ["Supported_Languages_Count", "supported_languages_count"]),
        _first_existing_column(df, ["Localization_Density", "localization_density"]),
        _first_existing_column(df, ["Market_Exposure_Days", "market_exposure_days"]),
    ]
    key_cols = [c for c in key_cols if c is not None]

    # missingno matrix는 행이 너무 많으면 '검은 벽'처럼 보여 발표 가치가 떨어짐
    # → 핵심 컬럼 위주 + 행 샘플링 버전을 기본으로 저장
    df_for_matrix = df[key_cols].copy() if key_cols else df.copy()
    df_for_matrix = _sample_rows_for_plot(df_for_matrix, max_rows=2500, seed=DEFAULT_RANDOM_SEED)

    fig = plt.figure(figsize=(12.8, 5.4), facecolor="white")
    ax = fig.add_subplot(111)
    ax.set_facecolor("white")
    # sparkline은 warning이 나기 쉬워 여기서는 끔(시각도 더 깔끔)
    msno.matrix(df_for_matrix, ax=ax, fontsize=11, sparkline=False, color=(0.2, 0.45, 0.75))
    ax.set_title("결측치 패턴 (Missingno Matrix) — 핵심 컬럼 + 샘플링", pad=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_missingno_matrix_key_sample.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # missingno bar (핵심 피처 강조)
    if key_cols:
        fig = plt.figure(figsize=(12, 5.2), facecolor="white")
        ax = fig.add_subplot(111)
        ax.set_facecolor("white")
        msno.bar(df[key_cols], ax=ax, fontsize=11, color="#4C72B0")
        ax.set_title("핵심 피처 결측치 현황 (장르/가격 등)", pad=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "eda_missingno_key_features_bar.png", dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        # 발표용(가독성 강화): 결측 비율 % 바차트 + 값 라벨
        _bar_missingness_percent(df, key_cols, out_dir / "eda_missing_key_features_percent_clean.png")


def viz_revenue_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    rev_col = _first_existing_column(df, ["Estimated_Revenue", "revenue", "매출"])
    if rev_col is None:
        raise KeyError("매출 컬럼을 찾지 못했습니다. 후보: Estimated_Revenue / revenue / 매출")

    rev = pd.to_numeric(df[rev_col], errors="coerce").dropna()
    rev = rev[rev >= 0]
    if rev.empty:
        raise ValueError("매출 데이터가 비어있거나 모두 NaN입니다.")

    # 강한 스큐를 '보이게' 하기 위해: 원본/로그 변환을 같은 figure에 배치
    rev_log = np.log1p(rev.to_numpy(dtype=float))
    p99 = float(np.quantile(rev, 0.99))

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.0), facecolor="white")

    # (왼쪽) 원본 매출 히스토그램: 긴 꼬리 때문에 왼쪽에 뭉개지는 모습
    ax0 = axes[0]
    counts0, _, _ = ax0.hist(
        rev,
        bins=35,
        color="#5e82b1",
        edgecolor="white",
        linewidth=0.35,
        rwidth=0.62,  # 막대 너비 줄이기(발표 가독성)
    )
    _apply_hist_style(ax0)
    ax0.set_title("매출 분포(원본) — 강한 Skew", fontweight="bold", pad=10, color="#2b2b2b")
    ax0.set_xlabel("Estimated Revenue")
    ax0.set_ylabel("Count of games")
    ax0.xaxis.set_major_formatter(FuncFormatter(_thousands_k_m_formatter))
    ax0.annotate(
        "롱테일(AAA/대작) 때문에\n대부분 구간이 눌려 보임",
        xy=(np.quantile(rev, 0.95), float(np.max(counts0)) * 0.55),
        xytext=(np.quantile(rev, 0.35), float(np.max(counts0)) * 0.85),
        fontsize=12,
        color="crimson",
        arrowprops=dict(arrowstyle="->", color="crimson", lw=1.6),
        ha="center",
        va="center",
    )

    # (오른쪽) log1p 변환 히스토그램: 분포가 펴지는 모습
    ax1 = axes[1]
    ax1.hist(
        rev_log,
        bins=35,
        color="#6aa873",
        edgecolor="white",
        linewidth=0.35,
        rwidth=0.62,
    )
    _apply_hist_style(ax1)
    ax1.set_title(r"매출 분포($\log(1+x)$) — 왜도 완화", fontweight="bold", pad=10, color="#2b2b2b")
    ax1.set_xlabel(r"$\log(1+\mathrm{Revenue})$")
    ax1.set_ylabel("Count of games")
    ax1.annotate(
        "대부분 구간이 펼쳐져\n모델 학습/해석이 쉬워짐",
        xy=(np.quantile(rev_log, 0.55), ax1.get_ylim()[1] * 0.55),
        xytext=(np.quantile(rev_log, 0.20), ax1.get_ylim()[1] * 0.85),
        fontsize=12,
        color="#1b7f3a",
        arrowprops=dict(arrowstyle="->", color="#1b7f3a", lw=1.6),
        ha="center",
        va="center",
    )

    fig.suptitle("초기 매출 데이터의 Skew와 log1p 변환 필요성", fontweight="bold", y=1.02, color="#2b2b2b")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_dir / "eda_revenue_hist_raw_vs_log1p.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 보조 그림: 원본 매출을 99% 구간으로 줌인(대부분 데이터가 몰린 구간을 발표용으로 명확하게)
    fig, ax = plt.subplots(figsize=(13.5, 5.6), facecolor="white")
    ax.hist(
        rev[rev <= p99],
        bins=35,
        color="#5e82b1",
        edgecolor="white",
        linewidth=0.35,
        rwidth=0.62,
    )
    _apply_hist_style(ax)
    ax.set_title("매출 분포(원본) — 99% 구간 줌인", fontweight="bold", pad=10, color="#2b2b2b")
    ax.set_xlabel("Estimated Revenue (<= 99th percentile)")
    ax.set_ylabel("Count of games")
    ax.xaxis.set_major_formatter(FuncFormatter(_thousands_k_m_formatter))
    ax.annotate(
        "대부분의 인디 게임이\n이 구간에 밀집",
        xy=(np.quantile(rev[rev <= p99], 0.6), ax.get_ylim()[1] * 0.55),
        xytext=(np.quantile(rev[rev <= p99], 0.25), ax.get_ylim()[1] * 0.85),
        fontsize=12,
        color="#1f4e79",
        arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.6),
        ha="center",
        va="center",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "eda_revenue_hist_raw_zoom_p99.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 발표용 1장 요약(더 직관): 원본(줌인) vs log1p를 같은 톤으로 크게
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.0), facecolor="white")
    ax0, ax1 = axes
    ax0.hist(
        rev[rev <= p99],
        bins=35,
        color="#5e82b1",
        edgecolor="white",
        linewidth=0.35,
        rwidth=0.62,
    )
    _apply_hist_style(ax0)
    ax0.set_title("원본(99% 줌인)", fontweight="bold", color="#2b2b2b")
    ax0.set_xlabel("Revenue")
    ax0.set_ylabel("Count")
    ax0.xaxis.set_major_formatter(FuncFormatter(_thousands_k_m_formatter))

    ax1.hist(
        rev_log,
        bins=35,
        color="#6aa873",
        edgecolor="white",
        linewidth=0.35,
        rwidth=0.62,
    )
    _apply_hist_style(ax1)
    ax1.set_title(r"$\log(1+\mathrm{Revenue})$", fontweight="bold", color="#2b2b2b")
    ax1.set_xlabel("log1p(Revenue)")
    ax1.set_ylabel("Count")

    fig.suptitle("Skew → log1p 변환으로 분포가 '읽히는' 형태로 변환", fontweight="bold", y=0.995, color="#2b2b2b")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_dir / "eda_revenue_slide_clean.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def viz_review_outliers(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    review_col = _first_existing_column(df, ["overall_review_count", "review_count", "reviews", "리뷰 수"])
    if review_col is None:
        raise KeyError("리뷰 수 컬럼을 찾지 못했습니다. 후보: overall_review_count / review_count / reviews / 리뷰 수")

    reviews = pd.to_numeric(df[review_col], errors="coerce").dropna()
    if reviews.empty:
        raise ValueError("리뷰 수 데이터가 비어있거나 모두 NaN입니다.")
    p99 = float(np.quantile(reviews, 0.99))

    fig, ax = plt.subplots(figsize=(12.5, 5.0), facecolor="white")
    if _HAS_SEABORN:
        sns.boxplot(  # type: ignore[union-attr]
            x=reviews,
            ax=ax,
            color="#5e82b1",
            fliersize=3.2,
            linewidth=1.4,
            whis=1.5,
        )
    else:
        ax.boxplot(
            reviews.to_numpy(dtype=float),
            vert=False,
            widths=0.55,
            patch_artist=True,
            boxprops=dict(facecolor="#5e82b1", edgecolor="#5e82b1", linewidth=1.4, alpha=0.85),
            medianprops=dict(color="white", linewidth=2.0),
            whiskerprops=dict(color="#5e82b1", linewidth=1.2),
            capprops=dict(color="#5e82b1", linewidth=1.2),
            flierprops=dict(marker="o", markersize=3.2, markerfacecolor="#5e82b1", markeredgecolor="white", alpha=0.9),
        )
        ax.set_yticks([])
    _apply_box_style(ax)
    ax.set_title("리뷰 수(Box Plot) — AAA 아웃라이어로 박스가 찌그러짐", fontweight="bold", pad=10, color="#2b2b2b")
    ax.set_xlabel("Overall review count")

    q3 = float(np.nanquantile(reviews, 0.75))
    maxv = float(np.nanmax(reviews))
    ax.annotate(
        "AAA 대작(아웃라이어)\n→ 스케일을 지배",
        xy=(maxv, 0),
        xytext=(max(q3 * 2.0, 1.0), 0.25),
        textcoords=("data", "axes fraction"),
        fontsize=12,
        color="crimson",
        arrowprops=dict(arrowstyle="->", color="crimson", lw=1.6),
        ha="left",
        va="center",
    )

    fig.tight_layout()
    fig.savefig(out_dir / "eda_reviews_boxplot_outliers.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 보조 그림: AAA 제외(99% 구간) 줌인 — 박스 자체의 형태를 발표에서 보여주기 쉬움
    fig, ax = plt.subplots(figsize=(12.5, 4.8), facecolor="white")
    zoom = reviews[reviews <= p99]
    if _HAS_SEABORN:
        sns.boxplot(  # type: ignore[union-attr]
            x=zoom,
            ax=ax,
            color="#5e82b1",
            fliersize=3.2,
            linewidth=1.4,
            whis=1.5,
        )
    else:
        ax.boxplot(
            zoom.to_numpy(dtype=float),
            vert=False,
            widths=0.55,
            patch_artist=True,
            boxprops=dict(facecolor="#5e82b1", edgecolor="#5e82b1", linewidth=1.4, alpha=0.85),
            medianprops=dict(color="white", linewidth=2.0),
            whiskerprops=dict(color="#5e82b1", linewidth=1.2),
            capprops=dict(color="#5e82b1", linewidth=1.2),
            flierprops=dict(marker="o", markersize=3.2, markerfacecolor="#5e82b1", markeredgecolor="white", alpha=0.9),
        )
        ax.set_yticks([])
    _apply_box_style(ax)
    ax.set_title("리뷰 수(Box Plot) — 99% 구간(AAA 제외) 줌인", fontweight="bold", pad=10, color="#2b2b2b")
    ax.set_xlabel("Overall review count (<= 99th percentile)")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_reviews_boxplot_zoom_p99.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Steam 데이터 초기 EDA 시각화 생성")
    p.add_argument(
        "--data",
        type=str,
        default=DEFAULT_DATA,
        help=f"입력 CSV 경로(기본: {DEFAULT_DATA})",
    )
    p.add_argument(
        "--out",
        type=str,
        default="eda_outputs",
        help="이미지 저장 폴더(기본: eda_outputs)",
    )
    p.add_argument(
        "--font-scale",
        type=float,
        default=1.25,
        help="발표용 폰트 스케일(기본: 1.25)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = (base_dir / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    out_dir = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)

    _setup_style(font_scale=float(args.font_scale))
    df = _read_data(data_path)

    viz_missingness(df, out_dir)
    viz_revenue_distribution(df, out_dir)
    viz_review_outliers(df, out_dir)

    print(f"완료: {out_dir}")
    print("- eda_missingno_matrix_key_sample.png")
    print("- eda_missingno_key_features_bar.png (핵심 피처가 있는 경우)")
    print("- eda_revenue_hist_raw_vs_log1p.png")
    print("- eda_revenue_hist_raw_zoom_p99.png")
    print("- eda_reviews_boxplot_outliers.png")
    print("- eda_reviews_boxplot_zoom_p99.png")


if __name__ == "__main__":
    main()

