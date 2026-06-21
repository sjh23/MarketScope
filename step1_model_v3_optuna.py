"""
MarketScope - Step 1 Model v3 (A+B+D)
A: awards + Market_Exposure_Days 추가
B: 장르/카테고리 임계값 1%로 확대
D: Optuna 하이퍼파라미터 튜닝 (50 trials)
타깃: log1p(overall_review_count)
"""
import sys, warnings
import pandas as pd
import numpy as np
import optuna
import joblib, json
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ─── 1. 데이터 로드 ────────────────────────────────────────────────────
df = pd.read_csv("steam_final_analysis_paid_only.csv", low_memory=False)
print(f"원본 행 수: {len(df):,}")

# ─── 2. 출시 연도/월 파싱 ──────────────────────────────────────────────
df["release_date"] = pd.to_datetime(df["release_date"], format="%d %b, %Y", errors="coerce")
df["release_year"]  = df["release_date"].dt.year.astype("float32")
df["release_month"] = df["release_date"].dt.month.astype("float32")
df = df.dropna(subset=["release_year", "release_month"])
print(f"날짜 파싱 후 행 수: {len(df):,}")

# ─── 3. 가격 피처 ──────────────────────────────────────────────────────
price_cap = df["Effective_Price"].quantile(0.99)
df["price_capped"] = df["Effective_Price"].clip(upper=price_cap)
df["log_price"] = np.log1p(df["price_capped"])

# ─── 4. Market_Exposure_Days (출시 후 경과일 — A) ─────────────────────
# 리뷰는 시간에 따라 누적됨 → 강력한 예측 변수
# Track 1 모델 실험용으로 포함 (실제 서비스 시 제외 여부 별도 결정)
exp_cap = df["Market_Exposure_Days"].quantile(0.99)
df["exposure_days_capped"] = df["Market_Exposure_Days"].clip(upper=exp_cap)
df["log_exposure_days"] = np.log1p(df["exposure_days_capped"])

# ─── 5. awards (A) ────────────────────────────────────────────────────
awards_cap = df["awards"].quantile(0.99)
df["awards_capped"] = df["awards"].clip(upper=awards_cap)

# ─── 6. 장르 원핫인코딩 — 임계값 1% (B) ───────────────────────────────
df["genres"] = df["genres"].fillna("")
genre_series = df["genres"].str.get_dummies(sep=", ")
min_count = int(len(df) * 0.01)
genre_cols = genre_series.columns[genre_series.sum() >= min_count].tolist()
genre_df = genre_series[genre_cols].add_prefix("genre_")
print(f"채택된 장르 수: {len(genre_cols)} → {genre_cols}")

# ─── 7. 카테고리 원핫인코딩 — 임계값 1% (B) ─────────────────────────
df["categories"] = df["categories"].fillna("")
cat_series = df["categories"].str.get_dummies(sep=", ")
min_count_cat = int(len(df) * 0.01)
cat_cols = cat_series.columns[cat_series.sum() >= min_count_cat].tolist()
cat_df = cat_series[cat_cols].add_prefix("cat_")
print(f"채택된 카테고리 수: {len(cat_cols)} → {cat_cols}")

# ─── 8. 피처 조합 ──────────────────────────────────────────────────────
base_features = pd.DataFrame({
    "log_price":                 df["log_price"].values,
    "log_exposure_days":         df["log_exposure_days"].values,
    "awards_capped":             df["awards_capped"].values,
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
}, index=df.index)

genre_df.index = df.index
cat_df.index   = df.index

X = pd.concat([base_features, genre_df, cat_df], axis=1)
y = np.log1p(df["overall_review_count"])

print(f"\n최종 피처 수: {X.shape[1]}")
print(f"학습 샘플 수: {len(X):,}")

# ─── 9. 학습/테스트 분리 ───────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ─── 10. Optuna 하이퍼파라미터 튜닝 (D) ───────────────────────────────
print("\n[Optuna 튜닝 시작 — 50 trials]")

def objective(trial):
    params = {
        "n_estimators":       trial.suggest_int("n_estimators", 300, 1500),
        "learning_rate":      trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "max_depth":          trial.suggest_int("max_depth", 4, 10),
        "subsample":          trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":   trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight":   trial.suggest_int("min_child_weight", 1, 20),
        "reg_alpha":          trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":         trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "gamma":              trial.suggest_float("gamma", 0.0, 5.0),
        "random_state": 42,
        "n_jobs": -1,
    }
    model = XGBRegressor(**params)
    scores = cross_val_score(model, X_train, y_train, cv=3, scoring="r2", n_jobs=-1)
    return scores.mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50, show_progress_bar=True)

best_params = study.best_params
best_cv_r2  = study.best_value
print(f"\n최적 CV R²: {best_cv_r2:.4f}")
print(f"최적 파라미터: {best_params}")

# ─── 11. 최적 파라미터로 최종 학습 ────────────────────────────────────
print("\n[최종 모델 학습]")
final_model = XGBRegressor(
    **best_params,
    random_state=42,
    n_jobs=-1,
    early_stopping_rounds=40,
    eval_metric="rmse",
)
final_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False,
)

# ─── 12. 성능 평가 ─────────────────────────────────────────────────────
y_pred = final_model.predict(X_test)

r2  = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

y_test_orig = np.expm1(y_test)
y_pred_orig = np.expm1(np.clip(y_pred, 0, None))
mae_orig    = mean_absolute_error(y_test_orig, y_pred_orig)
median_orig = np.median(y_test_orig)

print("\n" + "="*55)
print(f"  R²  (log 타깃):          {r2:.4f}   (목표: 0.75)")
print(f"  CV R² (Optuna 최적):     {best_cv_r2:.4f}")
print(f"  MAE (log 타깃):          {mae:.4f}")
print(f"  MAE (원래 단위, 리뷰 수):  {mae_orig:,.0f}")
print(f"  테스트셋 중앙값 리뷰 수:    {median_orig:,.0f}")
print("="*55)

# ─── 13. 피처 중요도 상위 25 ───────────────────────────────────────────
importance = pd.Series(final_model.feature_importances_, index=X.columns)
top25 = importance.nlargest(25)
print("\n[피처 중요도 상위 25]")
for feat, imp in top25.items():
    bar = "█" * int(imp * 400)
    print(f"  {feat:<45} {imp:.4f}  {bar}")

# ─── 14. Optuna 상위 5 trial 요약 ─────────────────────────────────────
print("\n[Optuna 상위 5 trial]")
top_trials = sorted(study.trials, key=lambda t: t.value, reverse=True)[:5]
for i, t in enumerate(top_trials):
    print(f"  #{i+1}  R²={t.value:.4f}  lr={t.params['learning_rate']:.4f}  "
          f"depth={t.params['max_depth']}  n_est={t.params['n_estimators']}")

# ─── 15. 저장 ──────────────────────────────────────────────────────────
joblib.dump(final_model, "marketscope_v3_model.pkl")
with open("marketscope_v3_features.json", "w", encoding="utf-8") as f:
    json.dump(list(X.columns), f, ensure_ascii=False, indent=2)
with open("marketscope_v3_best_params.json", "w", encoding="utf-8") as f:
    json.dump(best_params, f, ensure_ascii=False, indent=2)

print("\n모델 저장 완료: marketscope_v3_model.pkl")
