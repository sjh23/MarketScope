"""
Estimated Revenue Distribution Comparison

요구사항
- estimated_revenue * 0.012 => revenue_usd
- 왼쪽: revenue_usd 히스토그램 (불균형/롱테일이 보이도록 y축 log)
- 오른쪽: np.log1p(revenue_usd) 히스토그램
- 배경 Pure White(#FFFFFF), 막대 royalblue
- 제목: "추정 매출 분포 분석"
- 저장: 04_추정매출_분포_비교.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager


def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p

    for name in ["steam_final_analysis.csv", "steam_final_analysis_paid_only.csv", "steam-games.csv", "steam_data.csv"]:
        cand = (base_dir / name).resolve()
        if cand.exists():
            return cand

    raise FileNotFoundError(
        "입력 CSV를 찾을 수 없습니다.\n"
        f"- 요청한 경로: {p}\n"
        "해결: --data에 실제 CSV 파일명을 지정하세요."
    )


def _pick_korean_font() -> None:
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="추정 매출(USD) raw vs log1p 분포 비교")
    p.add_argument("--data", type=str, default="steam_data.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="04_추정매출_분포_비교.png", help="저장 PNG 파일명/경로")
    p.add_argument(
        "--revenue-col",
        type=str,
        default="estimated_revenue",
        help="추정 매출 컬럼명(예: estimated_revenue 또는 Estimated_Revenue)",
    )
    p.add_argument("--usd-multiplier", type=float, default=0.012, help="USD 변환 배수 (기본 0.012)")
    p.add_argument("--bins", type=int, default=120, help="히스토그램 bin 개수")
    return p.parse_args()


def _pick_revenue_series(df: pd.DataFrame, revenue_col_arg: str) -> pd.Series:
    candidates = [revenue_col_arg, "estimated_revenue", "Estimated_Revenue", "추정 매출"]
    for c in candidates:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    raise KeyError(f"추정 매출 컬럼을 찾지 못했습니다. 사용 가능 후보: {candidates}")


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, low_memory=False)
    est_rev = _pick_revenue_series(df, args.revenue_col).fillna(0.0)
    est_rev = est_rev.clip(lower=0.0)

    revenue_usd = est_rev * float(args.usd_multiplier)
    revenue_log = np.log1p(revenue_usd.to_numpy(dtype=float))

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax_raw, ax_log) = plt.subplots(1, 2, figsize=(14.5, 6.2), facecolor="#FFFFFF")
    for ax in (ax_raw, ax_log):
        ax.set_facecolor("#FFFFFF")
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
        for s in ax.spines.values():
            s.set_color("#B5B5B5")
            s.set_linewidth(0.9)

    ax_raw.hist(revenue_usd.to_numpy(dtype=float), bins=int(args.bins), color="royalblue", edgecolor="white", linewidth=0.3)
    ax_raw.set_title("Raw (USD)", fontweight="bold")
    ax_raw.set_xlabel("revenue_usd")
    ax_raw.set_ylabel("count (log scale)")
    ax_raw.set_yscale("log")

    ax_log.hist(revenue_log, bins=int(args.bins), color="royalblue", edgecolor="white", linewidth=0.3)
    ax_log.set_title("Log (log1p)", fontweight="bold")
    ax_log.set_xlabel("log1p(revenue_usd)")
    ax_log.set_ylabel("count")

    fig.suptitle("추정 매출 분포 분석", fontsize=16, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

