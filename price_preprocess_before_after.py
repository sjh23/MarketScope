"""
03) 가격 데이터 전처리 전/후 비교 (Raw vs log1p)

요구사항
- 왼쪽: 로그 변환 전(Raw) 가격 분포 (Seaborn histplot) + KDE
- 오른쪽: 로그 변환 후(log1p) 가격 분포 + KDE
- 배경: #FFFFFF, 막대: royalblue, KDE: 짙은 남색
- INR(₹) → USD($) 변환: original_price * 0.012 → price_usd 컬럼 생성
- 왼쪽: 변환된 price_usd 분포(0~60 USD 범위) + KDE
- 오른쪽: log1p(price_usd) 분포 + KDE
- 한글화: 제목 '가격 분포 분석 (INR → USD 변환 및 로그 보정)', X축 '가격(USD)', 'log1p(가격)'
- 저장: 03_가격_루피보정_완료.png (300dpi)
"""

from __future__ import annotations

import argparse
import re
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
    # seaborn이 폰트 설정을 덮어쓸 수 있어 theme 이후 적용
    _pick_korean_font()


_NUM_RE = re.compile(r"([-+]?\d[\d,]*\.?\d*)")


def _to_price_numeric(s: pd.Series) -> pd.Series:
    # 문자열 통화 기호(₹, $, ₩ 등)가 섞여 있어도 숫자만 뽑아 float로 변환
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    extracted = s.astype(str).str.replace("\u00a0", " ", regex=False).str.extract(_NUM_RE, expand=False)
    return pd.to_numeric(extracted.str.replace(",", "", regex=False), errors="coerce")


def _pick_price_column(df: pd.DataFrame) -> str | None:
    # 유료 데이터셋이면 Effective_Price가 가장 깔끔함
    for c in ["Effective_Price", "effective_price", "discounted_price", "original_price", "price"]:
        if c in df.columns:
            return c
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="가격 전처리 전/후 분포 비교(히스토그램+KDE)")
    p.add_argument("--data", type=str, default="steam_data.csv", help="입력 CSV(없으면 자동 폴백)")
    p.add_argument("--out", type=str, default="03_가격_루피보정_완료.png", help="저장 PNG 경로")
    p.add_argument("--max-rows", type=int, default=25000, help="표시 최대 행 수(샘플링)")
    p.add_argument("--seed", type=int, default=42, help="샘플링 시드")
    p.add_argument("--inr-to-usd", type=float, default=0.012, help="INR→USD 환산 계수(기본 0.012)")
    return p.parse_args()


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

    # INR 원천 단위 확정: original_price를 사용해 USD로 변환
    if "original_price" not in df.columns:
        raise SystemExit("INR→USD 변환을 위해 original_price 컬럼이 필요하지만, 데이터에 없습니다.")

    price_inr = _to_price_numeric(df["original_price"])
    df["price_usd"] = price_inr * float(args.inr_to_usd)

    price_usd = df["price_usd"].dropna()
    price_usd = price_usd[(price_usd >= 0) & np.isfinite(price_usd)]
    if price_usd.empty:
        raise SystemExit("price_usd 데이터가 비어있거나 모두 NaN입니다. original_price 값을 확인하세요.")

    # Raw: 0~60 USD로 예쁘게(요구사항 고정)
    x_min, x_max = 0.0, 60.0
    price_log = np.log1p(price_usd.to_numpy(dtype=float))

    bar_color = "#4169E1"  # royalblue
    kde_color = "#061A4D"  # deep navy

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.0), facecolor="#FFFFFF")
    ax0, ax1 = axes

    # Before (Raw)
    _minimal_axes(ax0)
    sns.histplot(
        price_usd,
        bins=50,
        binrange=(x_min, x_max),
        stat="count",
        color=bar_color,
        alpha=0.72,
        edgecolor="white",
        linewidth=0.7,
        ax=ax0,
    )
    sns.kdeplot(
        price_usd,
        clip=(x_min, x_max),
        color=kde_color,
        linewidth=2.2,
        ax=ax0,
    )
    ax0.set_xlim(x_min, x_max)
    ax0.set_title("Before (Raw)", fontweight="bold", color="#222222", pad=10)
    ax0.set_xlabel("가격(USD)")
    ax0.set_ylabel("빈도(Count)")
    ax0.annotate(
        "0~20 구간에\n집중 + 롱테일",
        xy=(15, ax0.get_ylim()[1] * 0.55),
        xytext=(45, ax0.get_ylim()[1] * 0.85),
        arrowprops=dict(arrowstyle="->", lw=1.4, color="#B00020"),
        fontsize=12,
        color="#B00020",
        ha="center",
        va="center",
    )

    # After (log1p)
    _minimal_axes(ax1)
    sns.histplot(
        price_log,
        bins=30,
        stat="count",
        color=bar_color,
        alpha=0.72,
        edgecolor="white",
        linewidth=0.7,
        ax=ax1,
    )
    sns.kdeplot(
        price_log,
        color=kde_color,
        linewidth=2.2,
        ax=ax1,
    )
    ax1.set_title("After (log1p)", fontweight="bold", color="#222222", pad=10)
    ax1.set_xlabel("log1p(가격)")
    ax1.set_ylabel("빈도(Count)")

    fig.suptitle("가격 분포 분석", fontweight="bold", fontsize=18, y=0.995, color="#222222")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

