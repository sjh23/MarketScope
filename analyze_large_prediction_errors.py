"""
학습된 model.pkl 기준, 테스트 세트에서 |예측 - 실제| 가장 큰 게임 10개와 공통 패턴 요약.
(train_xgboost_revenue.py 와 동일한 CSV·분할·피처 전처리)
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from train_xgboost_revenue import (
    DATA_CSV,
    MODEL_PKL,
    MODEL_PREDICTS_LOG1P_REVENUE,
    TARGET,
    build_xy,
)


def primary_genre(genres) -> str:
    if genres is None or (isinstance(genres, float) and pd.isna(genres)):
        return "(없음)"
    s = str(genres).strip()
    if not s:
        return "(없음)"
    return s.split(",")[0].strip() or "(없음)"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    raw = pd.read_csv(DATA_CSV, low_memory=False)
    X, y = build_xy(raw)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = joblib.load(MODEL_PKL)
    pred_raw = model.predict(X_test)
    pred = np.expm1(pred_raw) if MODEL_PREDICTS_LOG1P_REVENUE else pred_raw
    y_actual = y_test.values.astype(float)
    abs_err = np.abs(pred - y_actual)
    signed = pred - y_actual

    test_idx = X_test.index
    meta = raw.loc[test_idx, ["app_id", "title", "genres", "discounted_price", "overall_review_count"]].copy()
    meta["actual_revenue"] = y_actual
    meta["predicted_revenue"] = pred
    meta["abs_error"] = abs_err
    meta["pred_minus_actual"] = signed
    meta["primary_genre"] = meta["genres"].map(primary_genre)

    top10 = meta.nlargest(10, "abs_error")

    print("=== 테스트 세트: 절대 오차 상위 10개 게임 ===\n")
    for rank, (_, row) in enumerate(top10.iterrows(), 1):
        direction = "과대 예측" if row["pred_minus_actual"] > 0 else "과소 예측"
        print(f"{rank:2}. [{row['app_id']}] {row['title'][:60]}{'…' if len(str(row['title'])) > 60 else ''}")
        print(f"    실제 추정매출: {row['actual_revenue']:,.0f}  |  모델 예측: {row['predicted_revenue']:,.0f}  |  |오차|: {row['abs_error']:,.0f} ({direction})")
        print(f"    장르(첫 태그): {row['primary_genre']}  |  리뷰수: {row['overall_review_count']}  |  표시가: {row['discounted_price']}")
        print()

    # 공통점 요약
    rest = meta.drop(index=top10.index)
    print("=== 이 10개의 공통점 (테스트 나머지와 비교) ===\n")
    over = (top10["pred_minus_actual"] > 0).sum()
    under = 10 - over
    print(f"- 예측 방향: 과대 예측 {over}개, 과소 예측 {under}개")

    print(f"- 실제 추정매출 중앙값: 상위오차10 = {top10['actual_revenue'].median():,.0f}  vs  나머지 테스트 = {rest['actual_revenue'].median():,.0f}")
    print(f"- 리뷰 수 중앙값:       상위오차10 = {top10['overall_review_count'].median():,.0f}  vs  나머지 테스트 = {rest['overall_review_count'].median():,.0f}")

    vc = top10["primary_genre"].value_counts()
    print(f"- 첫 장르 태그 분포: {vc.to_dict()}")

    freeish = top10["discounted_price"].astype(str).str.lower().str.contains("free").sum()
    print(f"- 표시가에 'Free' 포함: {freeish}/10")

    ratio = top10["actual_revenue"] / top10["overall_review_count"].replace(0, np.nan)
    print(f"- (실제매출/리뷰수) 중앙값(리뷰당 매출 프록시): {ratio.median():,.0f}  (나머지 테스트 동일 지표 중앙값: {(rest['actual_revenue']/rest['overall_review_count'].replace(0,np.nan)).median():,.0f})")


if __name__ == "__main__":
    main()
