"""
steam_final_analysis_paid_only.csv 기준 XGBoost 회귀 (유료 게임).

- 타깃: y = np.log1p(Estimated_Revenue) — 극단 매출 완화
- 하이퍼: n_estimators=1000, max_depth=6, learning_rate=0.05, colsample_bytree=0.8 등 유지
- 평가: 테스트 R²(로그 스케일), 원스케일 RMSE(np.expm1 예측)
- 피처 중요도: feature_importance_revenue_log.png (Interaction_Loc_Genre 강조)
- model.pkl 예측값은 log1p(매출) 공간 — 역변환 시 np.expm1 사용
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

DATA_CSV = Path(__file__).resolve().parent / "steam_final_analysis_paid_only.csv"
INTERACTION_COL = "Interaction_Loc_Genre"
IMPORTANCE_LOG_PNG = Path(__file__).resolve().parent / "feature_importance_revenue_log.png"
MODEL_JSON = Path(__file__).resolve().parent / "steam_model.json"
MODEL_PKL = Path(__file__).resolve().parent / "model.pkl"

# model.pkl 은 log1p(Estimated_Revenue) 를 예측함 (분석 스크립트에서 expm1 필요)
MODEL_PREDICTS_LOG1P_REVENUE = True

TARGET = "Estimated_Revenue"

# 원시 가격 문자열은 Estimated_Revenue 산출에 직접 쓰였으므로 제외(누수 완화).
NUMERIC_FEATURES = [
    "Market_Exposure_Days",
    "Localization_Density",
    "Genre_Dependency_Weight",
    "Supported_Languages_Count",
    "overall_review_count",
    "overall_review_%",
    "recent_review_count",
    "recent_review_%",
    "dlc_available",
    "age_rating",
    "awards",
]

BOOL_FEATURES = ["win_support", "mac_support", "linux_support"]

# 그래프용 한글 표기 (없으면 컬럼명 그대로)
FEATURE_LABEL_KO = {
    "Market_Exposure_Days": "시장 노출(일)",
    "Localization_Density": "현지화 밀도",
    "Interaction_Loc_Genre": "현지화×장르 상호작용",
    "Genre_Dependency_Weight": "장르 텍스트 의존 가중치",
    "Supported_Languages_Count": "지원 언어 수(추정)",
    "overall_review_count": "전체 리뷰 수",
    "overall_review_%": "전체 긍정 비율(%)",
    "overall_positive_ratio": "전체 긍정 비율(0~1)",
    "estimated_positive_reviews": "추정 긍정 리뷰 수(전체×비율)",
    "recent_review_count": "최근 리뷰 수",
    "recent_review_%": "최근 긍정 비율(%)",
    "dlc_available": "DLC 수",
    "age_rating": "연령 등급 플래그",
    "awards": "수상/추천 수",
    "win_support": "Windows 지원",
    "mac_support": "Mac 지원",
    "linux_support": "Linux 지원",
    "discount_pct": "할인율(%)",
}


def parse_discount_pct(val) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).strip()
    if not s:
        return 0.0
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return 0.0
    return float(m.group(0))


def build_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    out = pd.DataFrame(index=df.index)
    for c in NUMERIC_FEATURES:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    out["Interaction_Loc_Genre"] = out["Localization_Density"] * out["Genre_Dependency_Weight"]
    for c in BOOL_FEATURES:
        s = df[c]
        out[c] = (s == True) | (s.astype(str).str.lower() == "true")
        out[c] = out[c].astype(np.int8)
    out["discount_pct"] = df["discount_percentage"].map(parse_discount_pct)

    # Steam overall_review_% = 전체 리뷰 중 긍정 비율(%) → 0~1 비율 및 추정 긍정 리뷰 수
    pct = pd.to_numeric(out["overall_review_%"], errors="coerce") / 100.0
    out["overall_positive_ratio"] = pct.clip(lower=0.0, upper=1.0)
    out["estimated_positive_reviews"] = out["overall_review_count"] * out["overall_positive_ratio"]

    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.fillna(
        {
            "recent_review_count": 0,
            "recent_review_%": 0,
        }
    )
    y = pd.to_numeric(df[TARGET], errors="coerce")
    valid = out.notna().all(axis=1) & y.notna()
    return out.loc[valid], y.loc[valid]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    raw = pd.read_csv(DATA_CSV, low_memory=False)
    X, y_revenue = build_xy(raw)
    y_log = np.log1p(np.maximum(y_revenue.astype(float), 0.0))
    X_train, X_test, y_train_log, y_test_log = train_test_split(
        X,
        y_log,
        test_size=0.2,
        random_state=42,
    )

    model = XGBRegressor(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=60,
    )
    model.fit(
        X_train,
        y_train_log,
        eval_set=[(X_test, y_test_log)],
        verbose=False,
    )

    pred_log = model.predict(X_test)
    r2_log = r2_score(y_test_log, pred_log)
    rmse_log = float(np.sqrt(mean_squared_error(y_test_log, pred_log)))

    pred_revenue = np.expm1(pred_log)
    actual_revenue = np.expm1(y_test_log.values)
    rmse_revenue = float(np.sqrt(mean_squared_error(actual_revenue, pred_revenue)))
    r2_revenue = r2_score(actual_revenue, pred_revenue)

    print("=== XGBoost Regressor (Y = log1p(Estimated_Revenue), 유료) ===")
    print(f"데이터: {DATA_CSV}")
    print(f"학습 표본: {len(X_train):,} (80%) / 테스트 표본: {len(X_test):,} (20%)")
    print(f"테스트 R² (로그 스케일):     {r2_log:.4f}")
    print(f"테스트 RMSE (로그 스케일): {rmse_log:.4f}")
    print(f"테스트 RMSE (원 매출 스케일, expm1): {rmse_revenue:,.2f}")
    print(f"테스트 R² (원 매출 스케일, 참고): {r2_revenue:.4f}")
    print("(로그 타깃의 R²는 원 스케일 R²와 직접 비교되지 않습니다.)")

    importances = model.feature_importances_
    names = list(X_train.columns)
    order = np.argsort(importances)[::-1]
    sorted_imp = importances[order]
    sorted_names = [names[i] for i in order]
    labels = [FEATURE_LABEL_KO.get(n, n) for n in sorted_names]

    inter_idx = names.index(INTERACTION_COL) if INTERACTION_COL in names else -1
    inter_imp = float(importances[inter_idx]) if inter_idx >= 0 else 0.0
    inter_rank = int(np.sum(importances > inter_imp) + 1) if inter_idx >= 0 else -1
    n_feat = len(names)
    print(f"\n=== {INTERACTION_COL} (현지화×장르 상호작용) ===")
    print(f"중요도(weight): {inter_imp:.6f}  (전체 {n_feat}개 중 순위 {inter_rank}위)")
    if inter_imp >= 0.02:
        print("→ 상대적으로 자주 쓰이는 편(대략 2% 이상)으로 보입니다.")
    elif inter_imp >= 0.005:
        print("→ 일부 트리에서 쓰이지만 최상위 피처는 아닙니다.")
    else:
        print("→ 중요도가 매우 낮아, 다른 피처에 신호가 흡수된 상태입니다.")

    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans", "sans-serif"]
    plt.figure(figsize=(10, 6))
    y_pos = np.arange(len(labels))
    colors = [
        "#c51b7d" if sorted_names[i] == INTERACTION_COL else "steelblue"
        for i in range(len(sorted_names))
    ][::-1]
    plt.barh(y_pos[::-1], sorted_imp[::-1], color=colors, edgecolor="none")
    plt.yticks(y_pos[::-1], labels[::-1], fontsize=10)
    plt.xlabel("Feature importance (weight)", fontsize=11)
    plt.title("유료 게임 log1p(매출) — 피처 중요도 (Interaction 강조)", fontsize=12)
    plt.tight_layout()
    plt.savefig(IMPORTANCE_LOG_PNG, dpi=150)
    plt.close()
    print(f"\n피처 중요도 그래프 저장: {IMPORTANCE_LOG_PNG}")

    model.save_model(str(MODEL_JSON))
    joblib.dump(model, MODEL_PKL)
    print(f"모델 저장(JSON): {MODEL_JSON}")
    print(f"모델 저장(PKL): {MODEL_PKL}")


if __name__ == "__main__":
    main()
