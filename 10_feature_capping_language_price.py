"""
변수별 극단값(Feature Capping) — language_count / price

- language_count: 30 초과 → 30으로 캡(인디 게임 현실적 상한)
- price(USD): $100 초과 행 제거
- 1행 2열 막대: 정제 전 vs 캡 후 language_count 빈도 (royalblue)
- 저장: 10_변수범위_정제_결과.png
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from steam_final_analysis import supported_languages_count

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "steam_final_analysis.csv"
DEFAULT_OUT = BASE_DIR / "10_변수범위_정제_결과.png"

LANG_CAP = 30
PRICE_MAX_USD = 100.0

_NUM_RE = re.compile(r"([-+]?\d[\d,]*\.?\d*)")


def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p
    for name in ["steam_final_analysis.csv", "steam_final_analysis_paid_only.csv", "steam_data.csv", "steam-games.csv"]:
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
    """지훈 파이프라인과 동일: about_description → 스토어 본문 내 언어 이름 매칭 수(최소 1)."""
    if "about_description" not in df.columns:
        raise KeyError("about_description 컬럼이 필요합니다. (steam_final_analysis.csv 권장)")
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
    raise KeyError("가격 컬럼을 찾지 못했습니다. 후보: Effective_Price / discounted_price / original_price")


def _bar_freq_upto_cap(series: pd.Series, cap: int, *, bucket_tail: bool) -> tuple[np.ndarray, np.ndarray]:
    """x=1..cap 정수, bucket_tail이면 마지막 막대에 (값 >= cap) 빈도 합산."""
    s = series.astype(int)
    x = np.arange(1, cap + 1, dtype=int)
    if bucket_tail:
        y = np.array([int((s == i).sum()) for i in range(1, cap)] + [int((s >= cap).sum())], dtype=float)
    else:
        y = np.array([int((s == i).sum()) for i in range(1, cap + 1)], dtype=float)
    return x, y


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="language_count 캡핑 + 고가 제거 후 막대 그래프 비교")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA.name), help="입력 CSV")
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT.name), help="출력 PNG")
    p.add_argument("--lang-cap", type=int, default=LANG_CAP)
    p.add_argument("--max-price", type=float, default=PRICE_MAX_USD)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_path = _resolve_data_path(BASE_DIR, args.data)
    out_path = (BASE_DIR / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _pick_korean_font()
    df = pd.read_csv(data_path, low_memory=False)
    lang = _language_count_series(df)
    price_usd = _pick_price_usd(df)

    valid_lang = lang.notna()
    before = lang[valid_lang].astype(float)

    n_over_lang = int((before > float(args.lang_cap)).sum())
    high_price = price_usd.notna() & (price_usd > float(args.max_price))
    n_removed_price = int((valid_lang & high_price).sum())

    clean = valid_lang & price_usd.notna() & (price_usd <= float(args.max_price))
    after = lang[clean].astype(float).clip(upper=float(args.lang_cap))

    cap_i = int(args.lang_cap)

    print("=== 변수 범위 정제(Feature Capping) ===")
    print(f"입력: {data_path.name}")
    print(f"정제 전 language_count 유효 표본: {len(before):,}")
    print(f"  · language_count > {args.lang_cap}: {n_over_lang:,}건 (캡 대상)")
    print(f"  · price > ${args.max_price:.0f} (제거): {n_removed_price:,}건")
    print(f"정제 후 표본: {len(after):,} (가격 유효 & ≤ ${args.max_price:.0f}, 언어 수 ≤ {args.lang_cap} 캡)")

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150, facecolor="#FFFFFF")

    x_before, y_before = _bar_freq_upto_cap(before, cap_i, bucket_tail=True)
    x_after, y_after = _bar_freq_upto_cap(after, cap_i, bucket_tail=False)

    bar_kw = dict(color="royalblue", edgecolor="white", linewidth=0.6, width=0.85)

    ax0, ax1 = axes[0], axes[1]
    ax0.bar(x_before, y_before, **bar_kw)
    ax0.set_title(f"정제 전 (language_count)\nn={len(before):,}", fontweight="bold", fontsize=12)
    ax0.set_xlabel("language_count (마지막 막대: ≥캡 구간 합산)", fontsize=10)
    ax0.set_ylabel("빈도 (게임 수)", fontsize=11)

    ax1.bar(x_after, y_after, **bar_kw)
    ax1.set_title(f"정체 후 (≤{args.lang_cap}, price ≤ ${args.max_price:.0f})\nn={len(after):,}", fontweight="bold", fontsize=12)
    ax1.set_xlabel("language_count (지원 언어 수)", fontsize=11)
    ax1.set_ylabel("빈도 (게임 수)", fontsize=11)

    for ax in (ax0, ax1):
        ax.set_xticks(np.arange(1, cap_i + 1, 2))
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    if int(before.max()) <= cap_i:
        hi = min(cap_i, max(int(before.max()), int(after.max()), 1) + 1)
        if hi < cap_i:
            ax0.set_xlim(0.5, hi + 0.5)
            ax1.set_xlim(0.5, hi + 0.5)
            ticks = np.arange(1, hi + 1, 2 if hi > 8 else 1)
            ax0.set_xticks(ticks)
            ax1.set_xticks(ticks)

    fig.suptitle("변수 범위 정제", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"저장: {out_path}")


if __name__ == "__main__":
    main()
