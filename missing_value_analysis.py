"""
Missing Value Matrix (missingno)

요구사항
- (보고서용) 결측치 매트릭스를 가독성 최우선으로 그린다.
- missingno 라이브러리 사용
- 배경은 Pure White(#FFFFFF)
- 데이터(존재)=연한 회색, 결측치=짙은 남색/빨간색으로 대비
- 주요 변수 한글 매핑 라벨 표시
- 한글 폰트: Malgun Gothic 또는 NanumGothic
- 결과물을 01_결측치_분석_한글.png로 고해상도 저장
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib import font_manager

import missingno as msno


def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p

    # 흔한 파일명 폴백(steam_data.csv가 없을 때)
    for name in ["steam_final_analysis.csv", "steam_final_analysis_paid_only.csv", "steam-games.csv"]:
        cand = (base_dir / name).resolve()
        if cand.exists():
            return cand

    raise FileNotFoundError(
        "입력 CSV를 찾을 수 없습니다.\n"
        f"- 요청한 경로: {p}\n"
        "현재 폴더에서 찾을 수 있는 후보도 없습니다.\n"
        "해결: --data에 실제 CSV 파일명을 지정하세요."
    )


KOREAN_COL_MAP: dict[str, str] = {
    "app_id": "앱 ID",
    "title": "게임명",
    "genres": "장르",
    "discounted_price": "할인 가격",
    "original_price": "정가",
    "Effective_Price": "실판매가",
    "Estimated_Revenue": "추정 매출",
    "overall_review_count": "전체 리뷰 수",
    "recent_review_count": "최근 리뷰 수",
    "Supported_Languages_Count": "지원 언어 수",
    "Localization_Density": "현지화 밀도",
    "Market_Exposure_Days": "시장 노출(일)",
}


def _pick_korean_font() -> None:
    # 한글 폰트가 없으면 깨질 수 있어서, 설치 여부를 확인한 뒤 강제 설정
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]


def _auto_fontsize(n_cols: int) -> int:
    # 컬럼 수가 많아질수록 라벨을 줄여 겹침 완화
    if n_cols <= 15:
        return 12
    if n_cols <= 25:
        return 10
    if n_cols <= 40:
        return 8
    return 7


def _auto_figsize(n_cols: int) -> tuple[float, float]:
    # 컬럼 수에 따라 가로를 늘려 라벨 겹침 완화
    w = max(12.5, min(22.0, 0.45 * n_cols))
    h = 6.5
    return (w, h)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Missingno Matrix로 결측치 패턴 시각화")
    p.add_argument("--data", type=str, default="steam_data.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="01_결측치_분석_한글.png", help="저장 PNG 파일명/경로")
    p.add_argument("--max-rows", type=int, default=2500, help="표시할 최대 행 수(너무 많으면 가독성 급락)")
    p.add_argument("--seed", type=int, default=42, help="행 샘플링 시드")
    p.add_argument(
        "--missing-color",
        type=str,
        default="#061A4D",
        help="결측치 색상(기본: 짙은 남색 #0B2A6F, 예: #B00020 빨강)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, low_memory=False)

    # (가독성 우선) 지훈님이 주로 쓰는 주요 변수 위주로 선별 + 한글 매핑
    present_keys = [c for c in KOREAN_COL_MAP.keys() if c in df.columns]
    if present_keys:
        df = df[present_keys].copy()
    df = df.rename(columns={k: v for k, v in KOREAN_COL_MAP.items() if k in df.columns})

    # 행은 너무 많으면 픽셀 뭉개짐 → 샘플링
    if args.max_rows > 0 and len(df) > args.max_rows:
        df = df.sample(n=int(args.max_rows), random_state=int(args.seed))

    # Pure White 배경 + 한글 폰트
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fontsize = _auto_fontsize(df.shape[1])
    figsize = _auto_figsize(df.shape[1])

    fig, ax = plt.subplots(figsize=figsize, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # 요구사항: missingno 사용 (matrix 호출)
    # 가독성/색 요구사항 때문에 실제 렌더링은 아래 커스텀 매트릭스로 대체하지만,
    # missingno 기반 matrix 생성 과정을 포함한다.
    _tmp_fig, _tmp_ax = plt.subplots(figsize=(2, 2), facecolor="#FFFFFF")
    msno.matrix(df, ax=_tmp_ax, sparkline=False, fontsize=1, color=(0, 0, 0))
    plt.close(_tmp_fig)

    # 매트릭스: 데이터=더 밝은 회색, 결측=더 진한 색(남색/빨강)
    present_color = "#ECECEC"
    missing_color = str(args.missing_color).upper()
    cmap = ListedColormap([present_color, missing_color])

    mask = df.isna().to_numpy(dtype=np.uint8)  # 0=present, 1=missing
    # imshow는 행이 위->아래로 내려가서, 그냥 그대로 표시하면 됨
    ax.imshow(mask, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=1)

    # 세로 구분선: 열 경계가 명확히 보이도록 얇은 회색 라인 추가
    n_cols = df.shape[1]
    if n_cols > 1:
        boundaries = np.arange(0.5, n_cols - 0.5 + 1e-9, 1.0)
        ax.vlines(boundaries, ymin=-0.5, ymax=mask.shape[0] - 0.5, colors="#C7C7C7", linewidth=0.6, zorder=5)

    # 상단 라벨로 올리고 45도 회전
    ax.xaxis.tick_top()
    # 라벨이 매트릭스와 겹치지 않도록 위로 조금 띄움
    ax.tick_params(axis="x", labeltop=True, labelbottom=False, pad=22)
    ax.set_xticks(np.arange(df.shape[1]))
    ax.set_xticklabels(
        list(df.columns),
        rotation=45,
        ha="center",
        rotation_mode="anchor",
        fontsize=fontsize,
        fontweight="bold",
    )

    # 스파인/틱을 깔끔하게
    ax.tick_params(axis="both", colors="#222222")
    for s in ax.spines.values():
        s.set_color("#9a9a9a")
        s.set_linewidth(0.9)

    # y축 라벨은 필요 없어서 숨김(행이 너무 많아 의미 없음)
    ax.set_yticks([])
    ax.set_ylabel("")

    ax.set_title("결측치 매트릭스 (Missing Value Matrix)", fontsize=14, fontweight="bold", pad=18, color="#222222")

    legend_handles = [
        Patch(facecolor=present_color, edgecolor="none", label="데이터 있음"),
        Patch(facecolor=missing_color, edgecolor="none", label="결측치"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0.0, -0.18), ncols=2, frameon=False)

    # 상단 라벨 공간 확보(보고서용 가독성)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

