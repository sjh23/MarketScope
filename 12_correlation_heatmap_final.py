"""
상관계수 분석 (최종 정제 후) — steam_final_analysis 기반 로그 변수 히트맵

- 변수: log1p(가격), log1p(지원 언어 수), log1p(현지화 밀도), log1p(추정 매출)
- 정제: price ∈ [0.99, 100] USD, Estimated_Revenue > 0, overall_review_count > 0,
        language_count 캡 30 (프로젝트 변수 범위 정제와 동일)
- 디자인: 08_상관계수_정제전_Raw.png 와 동일 (coolwarm, 한글 폰트, annot)
- fmt: .2f / 타이틀: 상관계수 분석 (최종 정제 후)
- 저장: 12_상관계수_정제후_최종.png
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "steam_final_analysis.csv"
DEFAULT_OUT = BASE_DIR / "12_상관계수_정제후_최종.png"

MIN_PRICE = 0.99
MAX_PRICE_USD = 100.0
LANG_CAP = 30
_NUM_RE = re.compile(r"([-+]?\d[\d,]*\.?\d*)")


def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p
    for name in ["steam_final_analysis.csv", "steam_final_analysis_paid_only.csv"]:
        cand = (base_dir / name).resolve()
        if cand.exists():
            return cand
    raise FileNotFoundError(f"입력 CSV를 찾을 수 없습니다: {p}")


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


def _parse_price_series_to_float(s: pd.Series) -> pd.Series:
    s_str = s.astype("string")
    free_mask = s_str.str.strip().str.lower().isin(["free", "free to play", "free-to-play", "무료", "0", "0.0"])
    extracted = s_str.str.extract(_NUM_RE, expand=False)
    extracted = extracted.str.replace(",", "", regex=False)
    out = pd.to_numeric(extracted, errors="coerce")
    out = out.where(~free_mask, 0.0)
    return out


def _infer_price_unit_and_convert_to_usd(price_raw: pd.Series) -> pd.Series:
    x = pd.to_numeric(price_raw, errors="coerce").replace([np.inf, -np.inf], np.nan)
    pos = x[(x > 0) & x.notna()]
    if len(pos) == 0:
        return x.fillna(0.0).clip(lower=0.0)
    p99 = float(pos.quantile(0.99))
    if p99 > 200.0:
        return (x / 100.0).fillna(0.0).clip(lower=0.0)
    return x.fillna(0.0).clip(lower=0.0)


def _pick_price_usd(df: pd.DataFrame) -> pd.Series:
    if "Effective_Price" in df.columns:
        s = pd.to_numeric(df["Effective_Price"], errors="coerce")
        if s.notna().any():
            return s.fillna(0.0).clip(lower=0.0)
    for col in ["discounted_price", "original_price"]:
        if col in df.columns:
            parsed = _parse_price_series_to_float(df[col])
            if parsed.notna().any():
                return _infer_price_unit_and_convert_to_usd(parsed)
    raise KeyError("가격 컬럼을 찾지 못했습니다.")


def build_final_log_features(df: pd.DataFrame) -> pd.DataFrame:
    price = _pick_price_usd(df)
    rev = pd.to_numeric(df["Estimated_Revenue"], errors="coerce")
    reviews = pd.to_numeric(df["overall_review_count"], errors="coerce")
    gw = pd.to_numeric(df["Genre_Dependency_Weight"], errors="coerce")
    lang = pd.to_numeric(df["Supported_Languages_Count"], errors="coerce").clip(lower=0.0, upper=float(LANG_CAP))
    loc = gw * lang

    ok = (
        (price >= MIN_PRICE)
        & (price <= MAX_PRICE_USD)
        & (rev > 0)
        & (reviews > 0)
        & rev.notna()
        & reviews.notna()
        & lang.notna()
        & loc.notna()
        & gw.notna()
    )

    p = price[ok]
    lc = lang[ok]
    ld = loc[ok]
    er = rev[ok]

    return pd.DataFrame(
        {
            "가격": np.log1p(p.to_numpy(dtype=float)),
            "지원 언어 수": np.log1p(lc.to_numpy(dtype=float)),
            "현지화 밀도": np.log1p(ld.to_numpy(dtype=float)),
            "추정 매출": np.log1p(er.to_numpy(dtype=float)),
        }
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="최종 정제 후 상관계수 히트맵")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA.name))
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT.name))
    return p.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    args = parse_args()
    data_path = _resolve_data_path(BASE_DIR, args.data)
    out_path = (BASE_DIR / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)

    df = pd.read_csv(data_path, low_memory=False)
    features = build_final_log_features(df)
    corr = features.corr(method="pearson")

    var_order = ["가격", "지원 언어 수", "현지화 밀도", "추정 매출"]
    corr = corr.reindex(index=var_order, columns=var_order)

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    _pick_korean_font()

    fig, ax = plt.subplots(figsize=(8.5, 7.0), facecolor="#FFFFFF")
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        linewidths=0.6,
        linecolor="white",
        square=True,
        cbar_kws={"shrink": 0.85, "label": "Pearson r"},
        annot_kws={"fontsize": 12, "fontweight": "bold"},
        ax=ax,
    )

    ax.set_title("상관계수 분석 (최종 정제 후)", fontsize=15, fontweight="bold", pad=14)
    ax.tick_params(axis="x", labelrotation=20)
    ax.tick_params(axis="y", labelrotation=0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print("=== 상관계수 분석 (최종 정제 후) ===")
    print(f"입력: {data_path.name}")
    print(f"최종 표본 수: {len(features):,}")
    print(f"저장: {out_path}")
    print("\n[Pearson 상관계수]")
    print(corr.round(4).to_string())


if __name__ == "__main__":
    main()
