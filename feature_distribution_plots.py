"""
02) 주요 피처 분포도(Distribution Plot) — 전처리 근거용

요구사항
- 대상 피처: 정가/가격, 추정 매출, 지원 언어 수, 현지화 밀도 등 핵심 수치형 변수
- Seaborn histplot/displot 사용 + KDE(밀도 곡선) 반드시 포함
- 배경: 순백색(#FFFFFF), 격자 최소화
- 막대 색상: royalblue 계열(통일감)
- 한글 폰트(Malgun Gothic) 깨짐 방지
- 여러 그래프를 한 화면에 그리드로 배치
- 저장: 02_피처별_분포분석.png (고해상도)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

import seaborn as sns


def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p

    # 가격(Effective_Price)까지 포함된 유료 전용 데이터가 있으면 우선 사용
    for name in ["steam_final_analysis_paid_only.csv", "steam_final_analysis.csv", "steam-games.csv"]:
        cand = (base_dir / name).resolve()
        if cand.exists():
            return cand

    raise FileNotFoundError(f"입력 CSV를 찾을 수 없습니다: {p}")


def _pick_korean_font() -> None:
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    plt.rcParams["axes.unicode_minus"] = False
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]


def _setup_style() -> None:
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    sns.set_theme(style="white", context="talk")
    # seaborn 테마가 폰트를 덮어쓰는 경우가 있어 theme 이후에 강제
    _pick_korean_font()


def _minimal_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8, alpha=0.18, color="#7d8793")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9a9a9a")
    ax.spines["bottom"].set_color("#9a9a9a")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors="#222222")


def _coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="주요 피처 분포도(hist + KDE) 생성")
    p.add_argument("--data", type=str, default="steam_data.csv", help="입력 CSV 경로(없으면 자동 폴백)")
    p.add_argument("--out", type=str, default="02_피처별_분포분석.png", help="저장 PNG 경로")
    p.add_argument("--max-rows", type=int, default=15000, help="표시할 최대 행 수(성능/가독성용 샘플링)")
    p.add_argument("--seed", type=int, default=42, help="샘플링 시드")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _setup_style()

    df = pd.read_csv(data_path, low_memory=False)
    if args.max_rows > 0 and len(df) > args.max_rows:
        df = df.sample(n=int(args.max_rows), random_state=int(args.seed))

    # 핵심 수치형 변수 후보(존재하는 것만 사용)
    # - 정가/가격: Effective_Price 우선, 없으면 original_price(숫자형일 때만)
    col_price = "Effective_Price" if "Effective_Price" in df.columns else ("original_price" if "original_price" in df.columns else None)
    col_rev = "Estimated_Revenue" if "Estimated_Revenue" in df.columns else None
    col_lang = "Supported_Languages_Count" if "Supported_Languages_Count" in df.columns else None
    col_loc = "Localization_Density" if "Localization_Density" in df.columns else None

    plots: list[tuple[str, pd.Series, str]] = []

    if col_price:
        s = _coerce_numeric(df[col_price]).dropna()
        if not s.empty:
            plots.append(("가격(정가/실판매가)", s[s >= 0], "가격"))

    if col_rev:
        s = _coerce_numeric(df[col_rev]).dropna()
        s = s[s >= 0]
        if not s.empty:
            # 전처리 근거: 매출은 왜도가 심하므로 log1p를 쓰는 것이 자연스러움 → 라벨에 명시
            plots.append(("추정 매출 (log1p)", pd.Series(np.log1p(s.to_numpy(dtype=float))), "log1p(매출)"))

    if col_lang:
        s = _coerce_numeric(df[col_lang]).dropna()
        if not s.empty:
            plots.append(("지원 언어 수", s[s >= 0], "지원 언어 수"))

    if col_loc:
        s = _coerce_numeric(df[col_loc]).dropna()
        if not s.empty:
            plots.append(("현지화 밀도", s, "현지화 밀도"))

    if not plots:
        raise SystemExit("표시할 핵심 수치형 변수를 찾지 못했습니다. (Effective_Price/Estimated_Revenue/Supported_Languages_Count/Localization_Density)")

    # 그리드 배치(최대 4개를 2x2로)
    plots = plots[:4]
    n = len(plots)
    ncols = 2
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(15.8, 9.0), facecolor="#FFFFFF")
    axes = np.array(axes).reshape(-1)

    bar_color = "#4169E1"  # royalblue
    kde_color = "#0B2A6F"  # 짙은 남색

    for i, (title, series, xlabel) in enumerate(plots):
        ax = axes[i]
        _minimal_axes(ax)

        sns.histplot(
            series,
            bins=40,
            kde=True,
            stat="density",
            color=bar_color,
            alpha=0.55,
            edgecolor="white",
            linewidth=0.6,
            ax=ax,
        )

        # KDE 라인의 색/두께를 확실히(Seaborn 내부 라인을 직접 컨트롤하기 위해 마지막 라인을 보정)
        if ax.lines:
            ax.lines[-1].set_color(kde_color)
            ax.lines[-1].set_linewidth(2.0)

        ax.set_title(title, fontweight="bold", pad=10, color="#222222")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("밀도(Density)")

    # 남는 subplot은 제거
    for j in range(n, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle("주요 피처 분포 분석 (Histogram + KDE)", fontweight="bold", fontsize=18, y=0.99, color="#222222")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=260, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

