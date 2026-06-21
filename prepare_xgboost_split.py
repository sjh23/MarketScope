"""
steam_final_analysis.csv → XGBoost용 학습/테스트 분할 (8:2, 장르 비율 층화).

층화 기준: genres 문자열의 첫 번째 태그(Steam 표기 순). 비어 있으면 'Unknown'.
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_CSV = Path(__file__).resolve().parent / "steam_final_analysis.csv"
TRAIN_CSV = Path(__file__).resolve().parent / "xgboost_train.csv"
TEST_CSV = Path(__file__).resolve().parent / "xgboost_test.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def primary_genre(genres: str | float) -> str:
    if genres is None or (isinstance(genres, float) and pd.isna(genres)):
        return "Unknown"
    s = str(genres).strip()
    if not s:
        return "Unknown"
    return s.split(",")[0].strip() or "Unknown"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["Stratify_Genre"] = df["genres"].map(primary_genre)

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["Stratify_Genre"],
    )

    train_df.to_csv(TRAIN_CSV, index=False, encoding="utf-8-sig")
    test_df.to_csv(TEST_CSV, index=False, encoding="utf-8-sig")

    print("=== XGBoost용 train / test 분할 ===")
    print(f"입력: {INPUT_CSV} ({len(df):,} 행)")
    print(f"학습: {TRAIN_CSV} ({len(train_df):,} 행, {len(train_df) / len(df):.0%})")
    print(f"테스트: {TEST_CSV} ({len(test_df):,} 행, {len(test_df) / len(df):.0%})")

    # 장르 비율 비교 (상위 몇 개)
    print("\n=== Stratify_Genre 비율 (학습 vs 테스트, 상위 8개) ===")
    full_prop = df["Stratify_Genre"].value_counts(normalize=True)
    top = full_prop.head(8).index
    comp = pd.DataFrame(
        {
            "전체": full_prop[top],
            "학습": train_df["Stratify_Genre"].value_counts(normalize=True).reindex(top).fillna(0),
            "테스트": test_df["Stratify_Genre"].value_counts(normalize=True).reindex(top).fillna(0),
        }
    )
    comp["학습-전체"] = (comp["학습"] - comp["전체"]).abs()
    comp["테스트-전체"] = (comp["테스트"] - comp["전체"]).abs()
    print(comp.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
