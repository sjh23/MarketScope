"""
MarketScope - Step 1 Model v2
트랙 1 (출시 전 모델): DLC 제거 + 가격/연령등급/장르/카테고리/출시연월 추가
타깃: log1p(overall_review_count)
"""
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

sys.stdout.reconfigure(encoding="utf-8")

# ─── 1. 데이터 로드 ────────────────────────────────────────────────────
df = pd.read_csv("steam_final_analysis_paid_only.csv", low_memory=False)
print(f"원본 행 수: {len(df):,}")

# ─── 2. 출시 연도/월 파싱 ──────────────────────────────────────────────
df["release_date"] = pd.to_datetime(df["release_date"], format="%d %b, %Y", errors="coerce")
df["release_year"]  = df["release_date"].dt.year.astype("float32")
df["release_month"] = df["release_date"].dt.month.astype("float32")
df = df.dropna(subset=["release_year", "release_month"])
print(f"날짜 파싱 후 행 수: {len(df):,}")

# ─── 3. 가격 피처 (Effective_Price: 이미 숫자, 루피 기준) ──────────────
# 가격 이상치 상한 캡핑 (99th percentile)
price_cap = df["Effective_Price"].quantile(0.99)
df["price_capped"] = df["Effective_Price"].clip(upper=price_cap)
df["log_price"] = np.log1p(df["price_capped"])

# ─── 4. 장르 원핫인코딩 (상위 빈도 장르만) ─────────────────────────────
df["genres"] = df["genres"].fillna("")
genre_series = df["genres"].str.get_dummies(sep=", ")

# 전체 게임의 2% 이상 등장하는 장르만 채택
min_count = int(len(df) * 0.02)
genre_cols = genre_series.columns[genre_series.sum() >= min_count].tolist()
genre_df = genre_series[genre_cols].add_prefix("genre_")
print(f"채택된 장르 수: {len(genre_cols)} → {genre_cols}")

# ─── 5. 카테고리 원핫인코딩 (상위 빈도 카테고리만) ─────────────────────
df["categories"] = df["categories"].fillna("")
cat_series = df["categories"].str.get_dummies(sep=", ")

min_count_cat = int(len(df) * 0.05)  # 5% 이상 등장
cat_cols = cat_series.columns[cat_series.sum() >= min_count_cat].tolist()
cat_df = cat_series[cat_cols].add_prefix("cat_")
print(f"채택된 카테고리 수: {len(cat_cols)} → {cat_cols}")

# ─── 6. 피처 조합 ──────────────────────────────────────────────────────
base_features = pd.DataFrame({
    "log_price":                 df["log_price"].values,
    "age_rating":                df["age_rating"].values,
    "release_year":              df["release_year"].values,
    "release_month":             df["release_month"].values,
    "Genre_Dependency_Weight":   df["Genre_Dependency_Weight"].values,
    "Supported_Languages_Count": df["Supported_Languages_Count"].values,
    "Localization_Density":      df["Localization_Density"].values,
    "Interaction_Loc_Genre":     df["Interaction_Loc_Genre"].values,
    "win_support":               df["win_support"].astype(int).values,
    "mac_support":               df["mac_support"].astype(int).values,
    "linux_support":             df["linux_support"].astype(int).values,
})

# 인덱스 맞추기
base_features.index = df.index
genre_df.index = df.index
cat_df.index = df.index

X = pd.concat([base_features, genre_df, cat_df], axis=1)
y = np.log1p(df["overall_review_count"])

print(f"\n최종 피처 수: {X.shape[1]}")
print(f"학습 샘플 수: {len(X):,}")

# ─── 7. 학습/테스트 분리 ───────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ─── 8. XGBoost 학습 ───────────────────────────────────────────────────
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    early_stopping_rounds=30,
    eval_metric="rmse",
)
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False,
)

# ─── 9. 성능 평가 ──────────────────────────────────────────────────────
y_pred = model.predict(X_test)

r2   = r2_score(y_test, y_pred)
mae  = mean_absolute_error(y_test, y_pred)

# log 역변환 후 원래 단위 MAE
y_test_orig = np.expm1(y_test)
y_pred_orig = np.expm1(np.clip(y_pred, 0, None))
mae_orig    = mean_absolute_error(y_test_orig, y_pred_orig)
median_orig = np.median(y_test_orig)

print("\n" + "="*50)
print(f"  R²  (log 타깃): {r2:.4f}")
print(f"  MAE (log 타깃): {mae:.4f}")
print(f"  MAE (원래 단위, 리뷰 수): {mae_orig:,.0f}")
print(f"  테스트셋 중앙값 리뷰 수:  {median_orig:,.0f}")
print("="*50)

# ─── 10. 피처 중요도 상위 20 ───────────────────────────────────────────
importance = pd.Series(model.feature_importances_, index=X.columns)
top20 = importance.nlargest(20)
print("\n[피처 중요도 상위 20]")
for feat, imp in top20.items():
    bar = "█" * int(imp * 300)
    print(f"  {feat:<40} {imp:.4f}  {bar}")

# ─── 11. 모델 저장 ─────────────────────────────────────────────────────
import joblib, json

joblib.dump(model, "marketscope_v2_model.pkl")
with open("marketscope_v2_features.json", "w", encoding="utf-8") as f:
    json.dump(list(X.columns), f, ensure_ascii=False, indent=2)

print("\n모델 저장 완료: marketscope_v2_model.pkl")
print("피처 목록 저장 완료: marketscope_v2_features.json")
