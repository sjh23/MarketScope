"""
상관계수 분석 (전처리 및 정제 전) - Raw Dataset 히트맵

요구사항
- 데이터: steam-games.csv (결측치 처리/무료 게임 제거/로그 변환 일체 없음)
- 변수 4종:
    * price                : 유효 가격(할인가 우선, 정가 fallback, Free=0). 결측 그대로.
    * language_count       : about_description 본문 내 지원 언어 수 (지훈님 파생 변수의 원본 카운트).
    * localization_density : Genre_Dependency_Weight × language_count (Localization_Density의 원본 정의).
    * estimated_revenue    : overall_review_count × price × 40 (정제 전 원본).
- 시각화: sns.heatmap, annot=True, cmap="coolwarm"
- 제목: "상관계수 분석 (전처리 및 정제 전)"
- 저장: 08_상관계수_정제전_Raw.png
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
RAW_CSV_PATH = BASE_DIR / "steam-games.csv"
OUTPUT_PATH = BASE_DIR / "08_상관계수_정제전_Raw.png"


# --- 장르 의존 가중치 (steam_final_analysis.py와 동일 정의) ---
GENRE_PATTERNS_5 = [r"Visual Novel", r"\bRPG\b", r"\bAdventure\b", r"\bStory\b"]
GENRE_PATTERNS_3 = [r"\bStrategy\b", r"\bSimulation\b", r"\bTactical\b", r"\bManagement\b"]
GENRE_PATTERNS_1 = [r"\bAction\b", r"\bRacing\b", r"\bSports\b", r"\bArcade\b"]


def genre_dependency_weight(genres: str | float | None) -> int:
    if genres is None or (isinstance(genres, float) and np.isnan(genres)):
        return 2
    text = str(genres).strip()
    if not text:
        return 2
    best: int | None = None
    for pat in GENRE_PATTERNS_5:
        if re.search(pat, text, flags=re.IGNORECASE):
            best = max(best or 0, 5)
    for pat in GENRE_PATTERNS_3:
        if re.search(pat, text, flags=re.IGNORECASE):
            best = max(best or 0, 3)
    for pat in GENRE_PATTERNS_1:
        if re.search(pat, text, flags=re.IGNORECASE):
            best = max(best or 0, 1)
    return int(best if best is not None else 2)


LANGUAGE_NAMES = sorted(
    [
        "Brazilian Portuguese", "Traditional Chinese", "Simplified Chinese",
        "Latin American Spanish", "English", "French", "German", "Spanish",
        "Italian", "Portuguese", "Russian", "Japanese", "Korean", "Chinese",
        "Polish", "Turkish", "Dutch", "Swedish", "Danish", "Norwegian",
        "Finnish", "Czech", "Hungarian", "Thai", "Vietnamese", "Ukrainian",
        "Arabic", "Greek", "Romanian", "Bulgarian", "Hebrew", "Indonesian",
    ],
    key=len,
    reverse=True,
)
_LANGUAGE_RE = re.compile("|".join(re.escape(n) for n in LANGUAGE_NAMES), re.IGNORECASE)


def supported_languages_count(about: str | float | None) -> float:
    # Raw 상태 보존: 본문이 결측이면 NaN 그대로 두어 어떠한 보정도 가하지 않음.
    if about is None or (isinstance(about, float) and np.isnan(about)):
        return np.nan
    found = {m.group(0).lower() for m in _LANGUAGE_RE.finditer(str(about))}
    return float(len(found)) if len(found) > 0 else np.nan


def parse_money_to_float(value: str | float | None) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    if not s:
        return None
    if s.lower() == "free":
        return 0.0
    cleaned = re.sub(r"[^\d.]", "", s)
    if not cleaned or cleaned == ".":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def effective_price(row: pd.Series) -> float | None:
    d = parse_money_to_float(row.get("discounted_price"))
    if d is not None and d > 0:
        return d
    o = parse_money_to_float(row.get("original_price"))
    if o is not None:
        return o
    return d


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


def build_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    price = df.apply(effective_price, axis=1).astype("float64")
    language_count = df["about_description"].map(supported_languages_count).astype("float64")
    genre_weight = df["genres"].map(genre_dependency_weight).astype("float64")
    localization_density = genre_weight * language_count
    reviews = pd.to_numeric(df["overall_review_count"], errors="coerce")
    estimated_revenue = reviews * price * 40.0

    return pd.DataFrame(
        {
            "price": price,
            "language_count": language_count,
            "localization_density": localization_density,
            "estimated_revenue": estimated_revenue,
        }
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Raw 데이터 파일을 찾을 수 없습니다: {RAW_CSV_PATH}")

    df_raw = pd.read_csv(RAW_CSV_PATH, low_memory=False)
    features = build_raw_features(df_raw)

    # 어떠한 dropna / 무료 게임 제거 / 로그 변환도 적용하지 않음.
    # .corr() 기본(pearson)은 결측치를 pairwise로 자연 처리하므로 Raw 상태 그대로 분석 가능.
    corr = features.corr(method="pearson")

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    _pick_korean_font()

    fig, ax = plt.subplots(figsize=(8.5, 7.0), facecolor="#FFFFFF")
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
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

    ax.set_title("상관계수 분석 (전처리 및 정제 전)", fontsize=15, fontweight="bold", pad=14)
    ax.tick_params(axis="x", labelrotation=20)
    ax.tick_params(axis="y", labelrotation=0)

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print("=== 상관계수 분석 (전처리 및 정제 전) ===")
    print(f"입력 데이터  : {RAW_CSV_PATH.name}  (총 {len(df_raw):,} 행, 정제·필터링 없음)")
    print(f"저장 파일    : {OUTPUT_PATH.name}")
    print("\n[유효 표본 수 / 변수]")
    print(features.count().to_string())
    print("\n[Pearson 상관계수 행렬]")
    print(corr.round(4).to_string())


if __name__ == "__main__":
    main()
