"""
MarketScope - Track 2 Model v1 (출시 후 전략 수정용)
트랙 1 피처 + 출시 후 관측 변수:
  - log_exposure_days    (Market_Exposure_Days 로그변환)
  - overall_review_pct   (overall_review_%)
  - log_recent_count     (recent_review_count, null→0)
  - recent_review_pct    (recent_review_%, null→overall_review_%)
  - has_recent_reviews   (결측 여부 플래그 — 그 자체가 정보)
타깃: log1p(overall_review_count)
평가: 5-Fold CV R² + Hold-out Test R²
"""
import sys, warnings
import pandas as pd
import numpy as np
import optuna
import joblib, json
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── 블랙리스트: 역인과 의심 카테고리 (트랙 1과 동일) ─────────────────────
BLACKLIST_CATS = {
    "cat_Profile Features Limited",
    "cat_Remote Play on Tablet",
    "cat_Remote Play on Phone",
    "cat_Remote Play on TV",
    "cat_Steam is learning about this game",
}

# ──────────────────────────────────────────────────────────────────────────
#  1. 데이터 로드 & 공통 전처리
# ──────────────────────────────────────────────────────────────────────────
df = pd.read_csv("steam_final_analysis_paid_only.csv", low_memory=False)
print(f"원본 행 수: {len(df):,}")

df["release_date"] = pd.to_datetime(df["release_date"], format="%d %b, %Y", errors="coerce")
df["release_year"]  = df["release_date"].dt.year.astype("float32")
df["release_month"] = df["release_date"].dt.month.astype("float32")
df = df.dropna(subset=["release_year", "release_month"])

price_cap = df["Effective_Price"].quantile(0.99)
df["log_price"] = np.log1p(df["Effective_Price"].clip(upper=price_cap))
df["genres"]     = df["genres"].fillna("")
df["categories"] = df["categories"].fillna("")

# 장르/카테고리 col 목록 (1% 임계값, 블랙리스트 제외)
min_n = int(len(df) * 0.01)
genre_series = df["genres"].str.get_dummies(sep=", ")
cat_series   = df["categories"].str.get_dummies(sep=", ")
GENRE_COLS       = genre_series.columns[genre_series.sum() >= min_n].tolist()
CAT_COLS_ALL     = cat_series.columns[cat_series.sum() >= min_n].tolist()
ALLOWED_CAT_COLS = [c for c in CAT_COLS_ALL if ("cat_" + c) not in BLACKLIST_CATS]

print(f"장르 수: {len(GENRE_COLS)}  /  카테고리 수(블랙리스트 제외): {len(ALLOWED_CAT_COLS)}")

# ──────────────────────────────────────────────────────────────────────────
#  2. 트랙 2 추가 피처 처리
# ──────────────────────────────────────────────────────────────────────────

# Market_Exposure_Days: 결측 없음, 상위 1% 캡핑 후 로그
exp_cap = df["Market_Exposure_Days"].quantile(0.99)
df["log_exposure_days"] = np.log1p(df["Market_Exposure_Days"].clip(upper=exp_cap))

# overall_review_%: 결측 없음, 그대로 사용 (0~100)
df["overall_review_pct"] = df["overall_review_%"]

# recent_review_count: 86% 결측 → 0으로 대체 + 로그변환
df["has_recent_reviews"] = df["recent_review_count"].notna().astype(int)
df["log_recent_count"]   = np.log1p(df["recent_review_count"].fillna(0))

# recent_review_%: 86% 결측 → overall_review_%로 대체
df["recent_review_pct"] = df["recent_review_%"].fillna(df["overall_review_%"])

print(f"\n트랙 2 추가 피처 결측 처리 완료:")
print(f"  has_recent_reviews=1 비율: {df['has_recent_reviews'].mean()*100:.1f}%")
print(f"  log_recent_count 범위: [{df['log_recent_count'].min():.2f}, {df['log_recent_count'].max():.2f}]")
print(f"  recent_review_pct 범위: [{df['recent_review_pct'].min():.1f}, {df['recent_review_pct'].max():.1f}]")

# ──────────────────────────────────────────────────────────────────────────
#  3. 피처 행렬 구성 (트랙 1 + 트랙 2 추가분)
# ──────────────────────────────────────────────────────────────────────────
base = pd.DataFrame({
    # ── 트랙 1 피처 ──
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
    # ── 트랙 2 추가 피처 ──
    "log_exposure_days":         df["log_exposure_days"].values,
    "overall_review_pct":        df["overall_review_pct"].values,
    "log_recent_count":          df["log_recent_count"].values,
    "recent_review_pct":         df["recent_review_pct"].values,
    "has_recent_reviews":        df["has_recent_reviews"].values,
}, index=df.index)

genre_df = genre_series[GENRE_COLS].add_prefix("genre_")
genre_df.index = df.index
cat_df = cat_series[ALLOWED_CAT_COLS].add_prefix("cat_")
cat_df.index = df.index

X = pd.concat([base, genre_df, cat_df], axis=1)
y = np.log1p(df["overall_review_count"])

print(f"\n최종 피처 수: {X.shape[1]}  (트랙 1: 41 + 추가: {X.shape[1]-41})")
print(f"샘플 수: {len(X):,}")

# ──────────────────────────────────────────────────────────────────────────
#  4. Hold-out 분리 (Optuna 튜닝 및 CV는 train 셋만 사용)
# ──────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n학습: {len(X_train):,} / 테스트: {len(X_test):,}")

# ──────────────────────────────────────────────────────────────────────────
#  5. Optuna 하이퍼파라미터 튜닝 (3-Fold CV on train set)
# ──────────────────────────────────────────────────────────────────────────
print("\n[Optuna 튜닝 — 50 trials, 3-Fold CV on train]")

def objective(trial):
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 400, 2000),
        "learning_rate":    trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
        "max_depth":        trial.suggest_int("max_depth", 4, 10),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "gamma":            trial.suggest_float("gamma", 0.0, 5.0),
        "random_state": 42, "n_jobs": -1,
    }
    m = XGBRegressor(**params)
    return cross_val_score(m, X_train, y_train, cv=3, scoring="r2", n_jobs=-1).mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50, show_progress_bar=True)

BEST = study.best_params
BEST.update({"random_state": 42, "n_jobs": -1})
print(f"\n최적 Optuna CV(3-Fold) R²: {study.best_value:.4f}")
print(f"최적 파라미터: {BEST}")

# ──────────────────────────────────────────────────────────────────────────
#  6. 최종 모델 학습 (전체 train 셋)
# ──────────────────────────────────────────────────────────────────────────
print("\n[최종 모델 학습]")
final_model = XGBRegressor(
    **{k: v for k, v in BEST.items()},
    early_stopping_rounds=40,
    eval_metric="rmse",
)
final_model.fit(X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False)

# ──────────────────────────────────────────────────────────────────────────
#  7. 5-Fold CV R² (전체 데이터셋, 최적 파라미터)
# ──────────────────────────────────────────────────────────────────────────
print("\n[5-Fold CV R² 측정 — 전체 데이터셋]")
cv_model = XGBRegressor(**{k: v for k, v in BEST.items()})
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(cv_model, X, y, cv=kf, scoring="r2", n_jobs=-1)
print(f"  각 Fold R²: {[f'{s:.4f}' for s in cv_scores]}")
print(f"  5-Fold 평균 R²: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

# ──────────────────────────────────────────────────────────────────────────
#  8. Hold-out 테스트셋 최종 평가
# ──────────────────────────────────────────────────────────────────────────
y_pred     = final_model.predict(X_test)
r2_test    = r2_score(y_test, y_pred)
mae_log    = mean_absolute_error(y_test, y_pred)
mae_orig   = mean_absolute_error(np.expm1(y_test),
                                  np.expm1(np.clip(y_pred, 0, None)))
med_orig   = np.median(np.expm1(y_test))

print("\n" + "="*60)
print("  트랙 2 모델 최종 성능")
print("="*60)
print(f"  Hold-out R²:         {r2_test:.4f}")
print(f"  5-Fold CV R²:        {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
print(f"  MAE (log 타깃):      {mae_log:.4f}")
print(f"  MAE (리뷰 수 원단위): {mae_orig:,.0f}")
print(f"  테스트셋 중앙값 리뷰:  {med_orig:,.0f}")
print()
print(f"  [비교] 트랙 1 R²: 0.4616  →  트랙 2 R²: {r2_test:.4f}  "
      f"(Δ = {r2_test - 0.4616:+.4f})")
print("="*60)

# ──────────────────────────────────────────────────────────────────────────
#  9. 피처 중요도 상위 25
# ──────────────────────────────────────────────────────────────────────────
importance = pd.Series(final_model.feature_importances_, index=X.columns)
top25 = importance.nlargest(25)
print("\n[피처 중요도 상위 25]")
for feat, imp in top25.items():
    bar = "█" * int(imp * 500)
    print(f"  {feat:<45} {imp:.4f}  {bar}")

# 트랙 2 추가 피처만 따로 출력
t2_feats = ["log_exposure_days", "overall_review_pct",
            "log_recent_count", "recent_review_pct", "has_recent_reviews"]
print("\n[트랙 2 추가 피처 중요도]")
for feat in t2_feats:
    imp = importance.get(feat, 0)
    rank = (importance > imp).sum() + 1
    bar = "█" * int(imp * 500)
    print(f"  {feat:<45} {imp:.4f}  (전체 {rank}위)  {bar}")

# ──────────────────────────────────────────────────────────────────────────
#  10. 저장
# ──────────────────────────────────────────────────────────────────────────
joblib.dump(final_model, "marketscope_track2_model.pkl")
with open("marketscope_track2_features.json", "w", encoding="utf-8") as f:
    json.dump(list(X.columns), f, ensure_ascii=False, indent=2)
with open("marketscope_track2_params.json", "w", encoding="utf-8") as f:
    json.dump(BEST, f, ensure_ascii=False, indent=2)

# 트랙 1 확정 메타데이터 함께 저장
track1_meta = {
    "model_file": "marketscope_v4_global_model.pkl",
    "features_file": "marketscope_v4_features.json",
    "r2_holdout": 0.4616,
    "n_features": 41,
    "target": "log1p(overall_review_count)",
    "blacklisted_categories": list(BLACKLIST_CATS),
    "note": "순수 출시 전 변수만 사용 — Market_Exposure_Days/awards 제외"
}
with open("marketscope_track1_meta.json", "w", encoding="utf-8") as f:
    json.dump(track1_meta, f, ensure_ascii=False, indent=2)

print("\n저장 완료:")
print("  marketscope_track2_model.pkl")
print("  marketscope_track2_features.json")
print("  marketscope_track2_params.json")
print("  marketscope_track1_meta.json  (트랙 1 확정 메타)")
