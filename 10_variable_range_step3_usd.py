"""
Step 3 — 변수 범위 정제 (USD 기준)

- 가격(price_usd): $100 초과 행 제거
- 언어 수(language_count): 30 초과 → 30 캡
- 시각화: 1행 2열 sns.boxplot(price), 좌 원본 Y=max, 우 Y 고정 0~110
- 저장: 10_변수범위_정제_USD기준.png, df_step3_cleaned.csv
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

from steam_final_analysis import supported_languages_count

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "steam_final_analysis.csv"
DEFAULT_PNG = BASE_DIR / "10_변수범위_정제_USD기준.png"
DEFAULT_CSV = BASE_DIR / "df_step3_cleaned.csv"

PRICE_CAP_USD = 100.0
YMAX_RIGHT = 110.0
LANG_CAP = 30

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


def _language_count_series(df: pd.DataFrame) -> pd.Series:
    if "about_description" not in df.columns:
        raise KeyError("about_description 컬럼이 필요합니다.")
    return df["about_description"].map(supported_languages_count).astype("float64")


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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step3 USD 변수 범위 정제 + 박스플롯")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA.name))
    p.add_argument("--png", type=str, default=str(DEFAULT_PNG.name))
    p.add_argument("--csv", type=str, default=str(DEFAULT_CSV.name))
    p.add_argument("--price-cap", type=float, default=PRICE_CAP_USD)
    p.add_argument("--lang-cap", type=int, default=LANG_CAP)
    p.add_argument("--ymax-right", type=float, default=YMAX_RIGHT)
    return p.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    args = parse_args()
    data_path = _resolve_data_path(BASE_DIR, args.data)
    png_path = (BASE_DIR / args.png).resolve() if not Path(args.png).is_absolute() else Path(args.png)
    csv_path = (BASE_DIR / args.csv).resolve() if not Path(args.csv).is_absolute() else Path(args.csv)

    df = pd.read_csv(data_path, low_memory=False)
    price_usd = _pick_price_usd(df)
    lang_raw = _language_count_series(df)

    mask_keep = price_usd.notna() & (price_usd <= float(args.price_cap))
    n_before = int(len(df))
    n_removed_price = int((price_usd.notna() & (price_usd > float(args.price_cap))).sum())

    df_step3 = df.loc[mask_keep].copy()
    df_step3["price_usd"] = price_usd.loc[mask_keep].to_numpy(dtype=float)
    df_step3["language_count_raw"] = lang_raw.loc[mask_keep].to_numpy(dtype=float)
    df_step3["language_count"] = np.minimum(df_step3["language_count_raw"].to_numpy(dtype=float), float(args.lang_cap))

    if "Genre_Dependency_Weight" in df_step3.columns:
        gw = pd.to_numeric(df_step3["Genre_Dependency_Weight"], errors="coerce")
        df_step3["Localization_Density"] = gw * df_step3["language_count"]
        if "Interaction_Loc_Genre" in df_step3.columns:
            df_step3["Interaction_Loc_Genre"] = df_step3["Localization_Density"] * gw

    n_after = len(df_step3)
    n_capped_lang = int((df_step3["language_count_raw"] > float(args.lang_cap)).sum())

    before_plot = price_usd.dropna()
    after_plot = df_step3["price_usd"]

    ymax_left = float(before_plot.max()) * 1.02 if len(before_plot) else 1.0

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    _pick_korean_font()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), dpi=160, facecolor="#FFFFFF")

    flier_kw = dict(marker="o", markerfacecolor="crimson", markeredgecolor="crimson", markersize=3.5, alpha=0.5, linewidth=0.6)
    box_kw = dict(facecolor="royalblue", edgecolor="royalblue", linewidth=1.2)
    median_kw = dict(color="white", linewidth=2.0)
    whisker_kw = dict(color="royalblue", linewidth=1.0)
    cap_kw = dict(color="royalblue", linewidth=1.0)

    for ax, series, y1, title in (
        (axes[0], before_plot, ymax_left, "정제 전"),
        (axes[1], after_plot, float(args.ymax_right), "정제 후"),
    ):
        sns.boxplot(
            y=series,
            ax=ax,
            orient="v",
            width=0.42,
            color="royalblue",
            flierprops=flier_kw,
            boxprops=box_kw,
            medianprops=median_kw,
            whiskerprops=whisker_kw,
            capprops=cap_kw,
        )
        ax.set_ylim(0.0, y1)
        if ax is axes[1]:
            ax.set_title(title, fontsize=14, fontweight="bold", pad=12, color="royalblue")
        else:
            ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
        ax.set_ylabel("가격 (USD)", fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_xticks([])
        ax.grid(axis="y", alpha=0.28, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].text(
        0.98,
        0.98,
        rf"가격 상한: \${int(args.price_cap)} / 언어 상한: {int(args.lang_cap)}",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="royalblue", linewidth=1.5, alpha=0.96),
    )

    fig.suptitle("변수 범위 정제 (Step 3, USD)", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(png_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    df_step3.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print("=== Step 3 변수 범위 정제 (USD) ===")
    print(f"입력: {data_path.name}  행 {n_before:,}")
    print(f"가격 > ${args.price_cap:.0f} 제거: {n_removed_price:,}건 → 잔여 {n_after:,}")
    print(f"언어 수 > {args.lang_cap} 캡 적용 행: {n_capped_lang:,}")
    print(f"PNG: {png_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
