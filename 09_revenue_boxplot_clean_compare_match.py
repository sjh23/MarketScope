"""
대작 게임 정제 전후 비교 — log1p(가격) vs log1p(매출 USD) 산점도 (07 스타일)

- 매출(USD): overall_review_count × price_USD × 40 (가격은 07/10과 동일 USD 추론)
- 좌: 전체 표본 산점도 (royalblue, 낮은 alpha)
- 우: 매출 상위 5% 행 제거 후 동일 산점도 + 축 자동 확대
- fig (16, 8), 흰 배경·연한 그리드, 한글 축 라벨
- 저장: 09_대작게임_정제_비교_데이터일치.png

(이전 박스플롯 버전은 참고 이미지와 동일한 시각 형태로 전환)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "steam_final_analysis.csv"
OUTPUT_PATH = BASE_DIR / "09_대작게임_정제_비교_데이터일치.png"

TOP_QUANTILE = 0.95
MAX_POINTS = 150_000
SEED = 42

_NUM_RE = re.compile(r"([-+]?\d[\d,]*\.?\d*)")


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


def _downsample_df(df: pd.DataFrame, max_points: int, seed: int) -> pd.DataFrame:
    if max_points <= 0 or len(df) <= max_points:
        return df
    return df.sample(n=int(max_points), random_state=int(seed))


def build_price_revenue_usd(df: pd.DataFrame) -> pd.DataFrame:
    price = _pick_price_usd(df)
    reviews = pd.to_numeric(df["overall_review_count"], errors="coerce")
    rev_usd = reviews * price * 40.0
    out = pd.DataFrame({"price": price, "revenue_usd": rev_usd}).replace([np.inf, -np.inf], np.nan).dropna()
    out = out[out["revenue_usd"] >= 0].copy()
    out["log_price"] = np.log1p(out["price"].to_numpy(dtype=float))
    out["log_revenue"] = np.log1p(out["revenue_usd"].to_numpy(dtype=float))
    return out


def drop_top_revenue_pct(df: pd.DataFrame, q: float) -> pd.DataFrame:
    n = len(df)
    if n == 0:
        return df
    n_top = max(1, int(np.ceil(n * (1.0 - q))))
    drop_idx = df.sort_values("revenue_usd", ascending=False).head(n_top).index
    return df.drop(index=drop_idx)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    df = pd.read_csv(
        CSV_PATH,
        usecols=lambda c: c in {"discounted_price", "original_price", "overall_review_count", "Effective_Price"},
        low_memory=False,
    )
    df_all = build_price_revenue_usd(df)
    df_clean = drop_top_revenue_pct(df_all, TOP_QUANTILE)

    mean_before = float(df_all["revenue_usd"].mean())
    mean_after = float(df_clean["revenue_usd"].mean()) if len(df_clean) > 0 else 0.0
    red_pct = (1.0 - mean_after / mean_before) * 100.0 if mean_before > 0 else 0.0

    plot_before = _downsample_df(df_all, MAX_POINTS, SEED)
    plot_after = _downsample_df(df_clean, MAX_POINTS, SEED)

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    _pick_korean_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), facecolor="#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.grid(color="#E6E6E6", linewidth=0.8, alpha=0.95)

    sns.scatterplot(
        data=plot_before,
        x="log_price",
        y="log_revenue",
        alpha=0.1,
        s=5,
        color="royalblue",
        linewidth=0,
        ax=ax1,
    )
    ax1.set_title("정제 전 (AAA 게임 포함)", fontsize=14, fontweight="bold", pad=12)
    ax1.set_xlabel("log1p(가격)", fontsize=12)
    ax1.set_ylabel("log1p(매출 USD)", fontsize=12)
    ax1.set_xlim(-0.1, 5.0)
    ymax_left = min(20.0, float(plot_before["log_revenue"].max()) + 0.5)
    ax1.set_ylim(-0.2, ymax_left)

    ax1.text(
        0.5,
        0.93,
        "대다수 게임이 바닥에 한 줄로 깔림",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#555555", linewidth=1.0, alpha=0.95),
    )

    sns.scatterplot(
        data=plot_after,
        x="log_price",
        y="log_revenue",
        alpha=0.28,
        s=9,
        color="royalblue",
        linewidth=0,
        ax=ax2,
    )
    ax2.set_title("정제 후 (상위 5% 제거)", fontsize=14, fontweight="bold", pad=12, color="royalblue")
    ax2.set_xlabel("log1p(가격)", fontsize=12)
    ax2.set_ylabel("log1p(매출 USD)", fontsize=12)

    lp = plot_after["log_price"]
    lr = plot_after["log_revenue"]
    x0 = max(-0.05, float(lp.quantile(0.01)) - 0.15)
    x1 = min(5.0, float(lp.quantile(0.995)) + 0.2)
    y0 = max(-0.05, float(lr.quantile(0.01)) - 0.3)
    y1 = min(20.0, float(lr.quantile(0.995)) + 0.5)
    if x1 <= x0:
        x0, x1 = -0.1, 5.0
    if y1 <= y0:
        y0, y1 = 0.0, ymax_left
    ax2.set_xlim(x0, x1)
    ax2.set_ylim(y0, y1)

    mean_txt = (
        rf"평균 매출(USD): {mean_before / 10_000:,.1f}만\$ → {mean_after / 10_000:,.1f}만\$ (감소율 {red_pct:.1f}%)"
    )
    ax2.text(
        0.5,
        0.93,
        mean_txt,
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        color="#1a1a1a",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFF8DC", edgecolor="crimson", linewidth=1.8, alpha=0.98),
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print("=== 대작 정제 전후 산점도 (log1p 가격–매출 USD) ===")
    print(f"n 전체: {len(df_all):,}  |  상위 5% 제거 후: {len(df_clean):,}")
    print(f"평균 매출(USD): {mean_before:,.0f} → {mean_after:,.0f}  (감소율 {red_pct:.1f}%)")
    print(f"저장: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
