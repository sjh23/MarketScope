"""
최종 무결성 점검 — 유료(price ≥ 0.99) 표본에서 매출·리뷰 이상치 히트맵 (정제 전/후)

- 정제 전: Estimated_Revenue == 0 또는 overall_review_count == 0 인 유료 행을 포함한 2×2 건수 히트맵
- 정제 후: 해당 행 제거 후 동일 축·동일 vmax로 히트맵
- 스타일: 지훈 가이드(royalblue 계열 sequential cmap, 흰 배경, 한글 폰트) — 참조 image_71b7f6.png 미수급 시 프로젝트 공통 규격 준수
- 상단: 비정상 데이터 제거 결과 (n=... → n=...)
- 저장: 11_최종_무결성_점검_비교.png
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "steam_final_analysis.csv"
DEFAULT_OUT = BASE_DIR / "11_최종_무결성_점검_비교.png"

MIN_PRICE_PAID = 0.99
_NUM_RE = re.compile(r"([-+]?\d[\d,]*\.?\d*)")


def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p
    for name in ["steam_final_analysis.csv", "steam_final_analysis_paid_only.csv", "steam_data.csv"]:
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


def _revenue_series(df: pd.DataFrame) -> pd.Series:
    for col in ["Estimated_Revenue", "estimated_revenue", "추정 매출"]:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    raise KeyError("Estimated_Revenue 컬럼을 찾지 못했습니다.")


def _reviews_series(df: pd.DataFrame) -> pd.Series:
    for col in ["overall_review_count", "reviews_count", "Overall_Review_Count"]:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    raise KeyError("overall_review_count 컬럼을 찾지 못했습니다.")


def integrity_cross_counts(rev: pd.Series, reviews: pd.Series) -> pd.DataFrame:
    """
    행(Y): Estimated_Revenue == 0 / > 0  (결측은 0과 동일 취급해 결측·오류 구간에 포함)
    열(X): overall_review_count == 0 / > 0
    """
    r = pd.to_numeric(rev, errors="coerce").fillna(0.0)
    v = pd.to_numeric(reviews, errors="coerce").fillna(0.0)
    rev0 = r == 0.0
    rev1 = r > 0.0
    rv0 = v == 0.0
    rv1 = v > 0.0
    data = np.array(
        [
            [float((rev0 & rv0).sum()), float((rev0 & rv1).sum())],
            [float((rev1 & rv0).sum()), float((rev1 & rv1).sum())],
        ],
        dtype=float,
    )
    return pd.DataFrame(
        data,
        index=["매출 = 0", "매출 > 0"],
        columns=["리뷰 수 = 0", "리뷰 수 > 0"],
    )


def _royalblue_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "royalblue_seq",
        ["#FFFFFF", "#E8EEF9", "#4169E1", "#27408B"],
        N=256,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="유료 무결성 히트맵 정제 전/후 비교")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA.name))
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT.name))
    p.add_argument("--min-price", type=float, default=MIN_PRICE_PAID)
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
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _pick_korean_font()
    df = pd.read_csv(data_path, low_memory=False)
    price = _pick_price_usd(df)
    paid = price >= float(args.min_price)
    df_paid = df.loc[paid].copy()
    rev = _revenue_series(df_paid)
    reviews = _reviews_series(df_paid)

    before_mat = integrity_cross_counts(rev, reviews)
    n_before = int(len(df_paid))

    bad = (pd.to_numeric(rev, errors="coerce").fillna(0.0) == 0.0) | (pd.to_numeric(reviews, errors="coerce").fillna(0.0) == 0.0)
    df_clean_paid = df_paid.loc[~bad].copy()
    rev_a = _revenue_series(df_clean_paid)
    reviews_a = _reviews_series(df_clean_paid)
    after_mat = integrity_cross_counts(rev_a, reviews_a)
    n_after = int(len(df_clean_paid))

    vmax = float(np.nanmax(before_mat.to_numpy()))
    if vmax < 1.0:
        vmax = 1.0

    cmap = _royalblue_cmap()
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=160, facecolor="#FFFFFF", layout="constrained")

    heat_kw = dict(
        annot=True,
        fmt=".0f",
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        linewidths=1.0,
        linecolor="white",
        square=True,
        cbar=False,
        annot_kws={"fontsize": 12, "fontweight": "bold", "color": "#1a1a1a"},
    )

    sns.heatmap(before_mat, ax=axes[0], **heat_kw)
    sns.heatmap(after_mat, ax=axes[1], **heat_kw)

    for ax, title in zip(axes, ("정제 전 (유료, price ≥ 0.99)", "정제 후 (이상 행 제거)"), strict=True):
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.tick_params(axis="x", labelrotation=0, labelsize=11)
        ax.tick_params(axis="y", labelrotation=0, labelsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("")

    fig.suptitle(
        f"비정상 데이터 제거 결과 (n={n_before:,} → n={n_after:,})",
        fontsize=15,
        fontweight="bold",
        color="#1a1a1a",
    )

    norm = mcolors.Normalize(vmin=0.0, vmax=vmax)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, shrink=0.72, pad=0.02, aspect=26)
    cbar.set_label("건수", fontsize=11)
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print("=== 최종 무결성 점검 (유료 히트맵) ===")
    print(f"입력: {data_path.name}")
    print(f"유료 표본 n: {n_before:,} → {n_after:,} (제거 {n_before - n_after:,})")
    print("\n[정제 전 2×2 건수]")
    print(before_mat.astype(int).to_string())
    print("\n[정제 후 2×2 건수]")
    print(after_mat.astype(int).to_string())
    print(f"\n저장: {out_path}")


if __name__ == "__main__":
    main()
