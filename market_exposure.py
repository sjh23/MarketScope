"""
Steam 게임 CSV에 대해 기준일(2026-04-12) 기준 시장 노출 일수(Market_Exposure_Days)를 계산합니다.
"""

import sys
from pathlib import Path

import pandas as pd

BASE_DATE = pd.Timestamp("2026-04-12")
CSV_PATH = Path(__file__).resolve().parent / "steam-games.csv"


def parse_release_dates(series: pd.Series) -> pd.Series:
    """Steam 스토어 혼합 형식: '21 Aug, 2012' + 'Apr 2019' 등."""
    parsed = pd.to_datetime(series, errors="coerce", dayfirst=True)
    still_na = parsed.isna()
    if still_na.any():
        fallback = pd.to_datetime(series[still_na], errors="coerce", format="mixed")
        parsed = parsed.copy()
        parsed.loc[still_na] = fallback.values
    return parsed


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    df = pd.read_csv(CSV_PATH, low_memory=False)

    parsed = parse_release_dates(df["release_date"])
    invalid_mask = parsed.isna()

    df["release_date_parsed"] = parsed
    df["Market_Exposure_Days"] = (BASE_DATE - parsed).dt.days
    df.loc[df["Market_Exposure_Days"] < 0, "Market_Exposure_Days"] = pd.NA

    valid = df["Market_Exposure_Days"].dropna()

    print("=== Market_Exposure_Days 기초 통계 (유효 행만) ===")
    print(f"유효 행 수: {len(valid):,} / 전체 {len(df):,}")
    print(f"날짜 파싱 불가(NaT) 행 수: {invalid_mask.sum():,}")
    print(f"평균: {valid.mean():.2f}")
    print(f"최댓값: {valid.max():.0f}")


if __name__ == "__main__":
    main()
