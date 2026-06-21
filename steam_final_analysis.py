"""
steam-games.csv 전처리 후 steam_final_analysis.csv 저장.

- Market_Exposure_Days: market_exposure.py와 동일 로직
- Localization_Density: 장르 가중치(키워드 최고점) × 지원 언어 수 프록시
- Estimated_Revenue: overall_review_count × 유효 가격 × 40
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from market_exposure import BASE_DATE, CSV_PATH, parse_release_dates

OUTPUT_PATH = Path(__file__).resolve().parent / "steam_final_analysis.csv"

# --- 장르 가중치 (키워드 매칭, 최고점 채택, 미매칭 2점) ---
# 짧은 키워드는 단어 경계로 매칭 (예: 'History'에 'Story' 오탐 방지)
GENRE_PATTERNS_5 = [
    r"Visual Novel",
    r"\bRPG\b",
    r"\bAdventure\b",
    r"\bStory\b",
]
GENRE_PATTERNS_3 = [
    r"\bStrategy\b",
    r"\bSimulation\b",
    r"\bTactical\b",
    r"\bManagement\b",
]
GENRE_PATTERNS_1 = [
    r"\bAction\b",
    r"\bRacing\b",
    r"\bSports\b",
    r"\bArcade\b",
]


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
        "Brazilian Portuguese",
        "Traditional Chinese",
        "Simplified Chinese",
        "Latin American Spanish",
        "English",
        "French",
        "German",
        "Spanish",
        "Italian",
        "Portuguese",
        "Russian",
        "Japanese",
        "Korean",
        "Chinese",
        "Polish",
        "Turkish",
        "Dutch",
        "Swedish",
        "Danish",
        "Norwegian",
        "Finnish",
        "Czech",
        "Hungarian",
        "Thai",
        "Vietnamese",
        "Ukrainian",
        "Arabic",
        "Greek",
        "Romanian",
        "Bulgarian",
        "Hebrew",
        "Indonesian",
    ],
    key=len,
    reverse=True,
)
_LANGUAGE_RE = re.compile("|".join(re.escape(n) for n in LANGUAGE_NAMES), re.IGNORECASE)


def supported_languages_count(about: str | float | None) -> int:
    """스토어 본문에 나열된 언어 이름 수(데이터에 전용 컬럼 없음). 없으면 1."""
    if about is None or (isinstance(about, float) and np.isnan(about)):
        return 1
    found = {m.group(0).lower() for m in _LANGUAGE_RE.finditer(str(about))}
    return max(1, len(found))


def parse_money_to_float(value: str | float | None) -> float | None:
    """₹, $, €, £ 등 통화 문자열 → float. Free/빈값은 0 또는 None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    if not s or s.lower() == "free":
        return 0.0
    # 숫자·소수점만 남김 (천단위 콤마 제거)
    cleaned = re.sub(r"[^\d.]", "", s)
    if not cleaned or cleaned == ".":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def effective_price(row: pd.Series) -> float | None:
    """할인가 우선, 없으면 정가."""
    d = parse_money_to_float(row.get("discounted_price"))
    if d is not None and d > 0:
        return d
    o = parse_money_to_float(row.get("original_price"))
    if o is not None:
        return o
    return d  # 0.0 Free 등


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    df = pd.read_csv(CSV_PATH, low_memory=False)

    parsed = parse_release_dates(df["release_date"])
    df["release_date_parsed"] = parsed
    df["Market_Exposure_Days"] = (BASE_DATE - parsed).dt.days
    df.loc[df["Market_Exposure_Days"] < 0, "Market_Exposure_Days"] = pd.NA

    df["Genre_Dependency_Weight"] = df["genres"].map(genre_dependency_weight)
    df["Supported_Languages_Count"] = df["about_description"].map(supported_languages_count)
    df["Localization_Density"] = df["Genre_Dependency_Weight"] * df["Supported_Languages_Count"]
    # 장르 가중치 × 현지화 밀도 (장르 시너지를 강조한 상호작용)
    df["Interaction_Loc_Genre"] = df["Localization_Density"] * df["Genre_Dependency_Weight"]

    df["_price"] = df.apply(effective_price, axis=1)
    reviews = pd.to_numeric(df["overall_review_count"], errors="coerce")
    df["Estimated_Revenue"] = reviews * df["_price"] * 40.0

    df = df.drop(columns=["_price"], errors="ignore")

    feature_cols = ["Market_Exposure_Days", "Localization_Density", "Estimated_Revenue"]
    before = len(df)
    df_out = df.dropna(subset=feature_cols).copy()
    after = len(df_out)
    df_out = df_out.drop(columns=["release_date_parsed"], errors="ignore")

    df_out.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("=== steam_final_analysis ===")
    print(f"저장: {OUTPUT_PATH}")
    print(f"행 수: {after:,} (결측 제거 전 {before:,}, 제거 {before - after:,})")
    print(f"{feature_cols[0]} 평균: {df_out[feature_cols[0]].mean():.2f}")
    print(f"{feature_cols[1]} 평균: {df_out[feature_cols[1]].mean():.2f}")
    print(f"{feature_cols[2]} 평균: {df_out[feature_cols[2]].mean():.2f}")


if __name__ == "__main__":
    main()
