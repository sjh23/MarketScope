"""
Localization Density Distribution Comparison (Raw vs Log1p)

요구사항
- localization_density(지원 언어 수 / 게임 설명 글자 수) 컬럼 사용
- 1행 2열: Raw vs Log(np.log1p)
- 배경 Pure White(#FFFFFF), 막대 royalblue, 한글 폰트
- 제목: "현지화 밀도 분포 분석"
- x축: "현지화 밀도", "log1p(현지화 밀도)"
- 저장: 06_현지화밀도_범위최적화.png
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
    p = argparse.ArgumentParser(description="현지화 밀도 raw vs log1p 분포 비교")
    p.add_argument("--data", type=str, default="steam_data.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="06_현지화밀도_칼정렬_최종.png", help="저장 PNG 파일명/경로")
    p.add_argument(
        "--col",
        type=str,
        default="localization_density",
        help="현지화 밀도 컬럼명(예: localization_density, Localization_Density)",
    )
    return p.parse_args()


def _pick_density(df: pd.DataFrame, col_arg: str) -> pd.Series:
    candidates = [col_arg, "localization_density", "Localization_Density", "현지화 밀도"]
    for c in candidates:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    raise KeyError(f"현지화 밀도 컬럼을 찾지 못했습니다. 사용 가능 후보: {candidates}")


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    for s in ax.spines.values():
        s.set_color("#B5B5B5")
        s.set_linewidth(0.9)


def _value_counts_int_in_range(x: np.ndarray, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    xi = np.rint(x).astype(int)
    xi = xi[(xi >= lo) & (xi <= hi)]
    if xi.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    vals, cnts = np.unique(xi, return_counts=True)
    return vals, cnts


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, low_memory=False)
    dens = _pick_density(df, args.col)
    dens = dens.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0)
    dens_np = dens.to_numpy(dtype=float)
    dens_log = np.log1p(dens_np)

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax_raw, ax_log) = plt.subplots(1, 2, figsize=(14.5, 6.2), facecolor="#FFFFFF")
    _style_axes(ax_raw)
    _style_axes(ax_log)

    # Raw: barplot 스타일(값별 count) + 동일 두께(=shrink 0.7 느낌)
    raw_vals, raw_cnts = _value_counts_int_in_range(dens_np, lo=0, hi=7)
    ax_raw.bar(
        raw_vals,
        raw_cnts,
        width=0.7,
        color="royalblue",
        edgecolor="none",
        linewidth=0.0,
        align="center",
    )
    ax_raw.set_title("Before (Raw)", fontweight="bold")
    ax_raw.set_xlabel("현지화 밀도")
    ax_raw.set_ylabel("count")
    ax_raw.set_xlim(0.0, 7.0)
    ax_raw.set_xticks(list(range(8)))
    ax_raw.margins(x=0)

    # Log: raw 정수값을 log1p로 옮겨 동일 두께 막대를 세움(0.69, 1.10, 1.39, 1.79 등)
    log_centers = np.log1p(np.arange(0, 8, 1, dtype=float))  # tick 후보(0..7)
    log_x = np.log1p(raw_vals.astype(float)) if raw_vals.size else np.array([], dtype=float)
    if log_x.size >= 2:
        min_step = float(np.min(np.diff(np.sort(log_x))))
        bar_w = 0.7 * min_step
    else:
        bar_w = 0.12
    ax_log.bar(
        log_x,
        raw_cnts,
        width=bar_w,
        color="royalblue",
        edgecolor="none",
        linewidth=0.0,
        align="center",
    )
    ax_log.set_title("After (log1p)", fontweight="bold")
    ax_log.set_xlabel("log1p(현지화 밀도)")
    ax_log.set_ylabel("count")
    ax_log.set_xlim(0.0, 2.5)
    # 눈금은 "로그 값" 자체를 적어달라는 요구사항에 맞춰 표시
    show = log_centers[1:]  # 0은 생략(과도한 여백/중복 방지)
    show = show[show <= 2.5 + 1e-9]
    ax_log.set_xticks(show)
    ax_log.set_xticklabels([f"{v:.2f}" for v in show])
    ax_log.margins(x=0)

    fig.suptitle("현지화 밀도 분포 분석", fontsize=16, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

