"""
Language Count Distribution Comparison (Raw vs Log1p)

요구사항
- 한 행에 두 그래프: Raw vs Log(np.log1p)
- 배경 Pure White(#FFFFFF), 막대 royalblue
- 이산형 데이터(정수) 특징이 잘 보이도록 count 기반 막대 그래프
- 제목: "지원 언어 수 분포 분석 (전처리 전/후)"
- x축: "언어 수", "log1p(언어 수)"
- 저장: 05_지원언어수_가독성개선.png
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
    p = argparse.ArgumentParser(description="지원 언어 수 raw vs log1p 분포 비교")
    p.add_argument("--data", type=str, default="steam_data.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="05_지원언어수_가독성개선.png", help="저장 PNG 파일명/경로")
    p.add_argument(
        "--lang-col",
        type=str,
        default="language_count",
        help="지원 언어 수 컬럼명(예: language_count, Supported_Languages_Count)",
    )
    p.add_argument("--raw-max", type=int, default=10, help="Raw 축에서 강조할 최대 언어 수(기본 10)")
    return p.parse_args()


def _pick_language_count(df: pd.DataFrame, col_arg: str) -> pd.Series:
    candidates = [
        col_arg,
        "language_count",
        "Supported_Languages_Count",
        "supported_languages_count",
        "supported_language_count",
        "지원 언어 수",
    ]
    for c in candidates:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    raise KeyError(f"지원 언어 수 컬럼을 찾지 못했습니다. 사용 가능 후보: {candidates}")


def _gaussian_kde_1d(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """
    외부 의존성 없이 1D KDE를 근사.
    Silverman rule-of-thumb bandwidth + Gaussian kernel.
    """
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        return np.zeros_like(grid, dtype=float)
    if n == 1:
        # 단일 값이면 매우 좁은 커널로 표시
        bw = 1e-3
    else:
        std = float(np.std(x, ddof=1))
        iqr = float(np.subtract(*np.percentile(x, [75, 25])))
        sigma = min(std, iqr / 1.349) if (std > 0 and iqr > 0) else max(std, 1e-6)
        bw = 0.9 * sigma * (n ** (-1 / 5))
        bw = max(bw, 1e-6)

    u = (grid[:, None] - x[None, :]) / bw
    dens = np.mean(np.exp(-0.5 * u * u) / (np.sqrt(2 * np.pi) * bw), axis=1)
    return dens


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    for s in ax.spines.values():
        s.set_color("#B5B5B5")
        s.set_linewidth(0.9)


def _value_counts_int(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    xi = np.rint(x).astype(int)
    xi = xi[xi >= 0]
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
    lang = _pick_language_count(df, args.lang_col).fillna(0.0).clip(lower=0.0)
    lang_np = lang.to_numpy(dtype=float)
    lang_log = np.log1p(lang_np)

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax_raw, ax_log) = plt.subplots(1, 2, figsize=(14.5, 6.2), facecolor="#FFFFFF")
    _style_axes(ax_raw)
    _style_axes(ax_log)

    # Raw: 이산형(정수) 분포를 countplot 느낌의 막대로 명확히 표현
    raw_vals, raw_cnts = _value_counts_int(lang_np)
    ax_raw.bar(
        raw_vals,
        raw_cnts,
        width=0.78,
        color="royalblue",
        edgecolor="white",
        linewidth=1.0,
        alpha=0.95,
    )
    ax_raw.set_title("Raw", fontweight="bold")
    ax_raw.set_xlabel("언어 수")
    ax_raw.set_ylabel("count")
    # 대다수가 몰린 1~10을 잘 보이게
    raw_max = int(args.raw_max)
    ax_raw.set_xlim(0.5, raw_max + 0.5)
    ax_raw.set_xticks(np.arange(1, raw_max + 1, 1))

    # Log: log1p(정수) 위치에 굵은 막대를 배치해 값 간 구분이 명확하게 보이도록
    log_x = np.log1p(raw_vals.astype(float)) if raw_vals.size else np.array([], dtype=float)
    ax_log.bar(
        log_x,
        raw_cnts,
        width=0.18,
        color="royalblue",
        edgecolor="white",
        linewidth=1.0,
        alpha=0.95,
        align="center",
    )
    ax_log.set_title("Log (log1p)", fontweight="bold")
    ax_log.set_xlabel("log1p(언어 수)")
    ax_log.set_ylabel("count")
    ax_log.set_yscale("log")
    ax_log.set_xlim(left=0.0)
    if log_x.size:
        # 자주 언급되는 구간(1~10)을 눈금으로 잡아 0, 0.69, 1.10 등 구분이 보이게
        tick_raw = np.arange(1, raw_max + 1, 1)
        ax_log.set_xticks(np.log1p(tick_raw))
        ax_log.set_xticklabels([f"{v}" for v in tick_raw])

    fig.suptitle("지원 언어 수 분포 분석", fontsize=16, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

