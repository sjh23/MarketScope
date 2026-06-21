"""
MarketScope - Track 2 Model v2 (R² 0.80 목표)
베이스: 트랙 1 v5 피처 50개 (역인과 카테고리 제거)
추가 (트랙 2 출시 후 변수 5개):
  - log_exposure_days / overall_review_pct
  - log_recent_count / recent_review_pct / has_recent_reviews
트랙 1 v5에서 중요도 높았던 신규 피처도 포함:
  - log_dlc_count, has_dlc, has_content_warning
  - desc_length_norm, genre_count, category_count
  - log_dev_game_count, log_pub_game_count, title_length_norm
튜닝: Optuna 100 trials (3-Fold on train)
평가: 5-Fold CV R²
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

# ──────────────────────────────────────────────────────────────────────────
#  2. 트랙 1 v5 신규 피처 (DLC, 설명 길이, 개발사 등)
# ──────────────────────────────────────────────────────────────────────────
desc_cap = df["about_description"].fillna("").str.len().quantile(0.99)
df["desc_length_norm"]   = (df["about_description"].fillna("").str.len()
                             .clip(upper=desc_cap) / desc_cap)
df["genre_count"]        = df["genres"].apply(
    lambda x: len([g for g in x.split(", ") if g]))
df["category_count"]     = df["categories"].apply(
    lambda x: len([c for c in x.split(", ") if c]))

dev_cnt = df["developer"].value_counts()
pub_cnt = df["publisher"].value_counts()
df["log_dev_game_count"] = np.log1p(df["developer"].map(dev_cnt).fillna(1))
df["log_pub_game_count"] = np.log1p(df["publisher"].map(pub_cnt).fillna(1))

title_cap = df["title"].str.len().quantile(0.99)
df["title_length_norm"]  = df["title"].str.len().clip(upper=title_cap) / title_cap
df["has_dlc"]            = (df["dlc_available"] > 0).astype(int)
dlc_cap = df["dlc_available"].quantile(0.99)
df["log_dlc_count"]      = np.log1p(df["dlc_available"].clip(upper=dlc_cap))
df["has_content_warning"]= df["content_descriptor"].notna().astype(int)

# ──────────────────────────────────────────────────────────────────────────
#  3. 트랙 2 출시 후 변수
# ──────────────────────────────────────────────────────────────────────────
exp_cap = df["Market_Exposure_Days"].quantile(0.99)
df["log_exposure_days"]  = np.log1p(df["Market_Exposure_Days"].clip(upper=exp_cap))
df["overall_review_pct"] = df["overall_review_%"]
df["has_recent_reviews"] = df["recent_review_count"].notna().astype(int)
df["log_recent_count"]   = np.log1p(df["recent_review_count"].fillna(0))
df["recent_review_pct"]  = df["recent_review_%"].fillna(df["overall_review_%"])

# ──────────────────────────────────────────────────────────────────────────
#  4. 장르/카테고리 원핫 (1% 임계값, 블랙리스트 제외)
# ──────────────────────────────────────────────────────────────────────────
min_n = int(len(df) * 0.01)
genre_series     = df["genres"].str.get_dummies(sep=", ")
cat_series       = df["categories"].str.get_dummies(sep=", ")
GENRE_COLS       = genre_series.columns[genre_series.sum() >= min_n].tolist()
ALLOWED_CAT_COLS = [c for c in cat_series.columns[cat_series.sum() >= min_n]
                    if ("cat_" + c) not in BLACKLIST_CATS]

print(f"장르: {len(GENRE_COLS)}개 / 카테고리: {len(ALLOWED_CAT_COLS)}개")

# ──────────────────────────────────────────────────────────────────────────
#  5. 피처 행렬 구성
# ──────────────────────────────────────────────────────────────────────────
base = pd.DataFrame({
    # ── 트랙 1 v5 기존 피처 ──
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
    # ── 트랙 1 v5 신규 피처 ──
    "desc_length_norm":          df["desc_length_norm"].values,
    "genre_count":               df["genre_count"].values,
    "category_count":            df["category_count"].values,
    "log_dev_game_count":        df["log_dev_game_count"].values,
    "log_pub_game_count":        df["log_pub_game_count"].values,
    "title_length_norm":         df["title_length_norm"].values,
    "has_dlc":                   df["has_dlc"].values,
    "log_dlc_count":             df["log_dlc_count"].values,
    "has_content_warning":       df["has_content_warning"].values,
    # ── 트랙 2 출시 후 변수 ──
    "log_exposure_days":         df["log_exposure_days"].values,
    "overall_review_pct":        df["overall_review_pct"].values,
    "log_recent_count":          df["log_recent_count"].values,
    "recent_review_pct":         df["recent_review_pct"].values,
    "has_recent_reviews":        df["has_recent_reviews"].values,
}, index=df.index)

genre_df       = genre_series[GENRE_COLS].add_prefix("genre_")
genre_df.index = df.index
cat_df         = cat_series[ALLOWED_CAT_COLS].add_prefix("cat_")
cat_df.index   = df.index

X = pd.concat([base, genre_df, cat_df], axis=1)
y = np.log1p(df["overall_review_count"])

n_t1_base = 11   # 트랙 1 v4 기존
n_t1_new  = 9    # 트랙 1 v5 신규
n_t2_only = 5    # 트랙 2 출시 후
print(f"\n피처 수: {X.shape[1]}개  "
      f"(t1-base {n_t1_base} + t1-new {n_t1_new} + t2 {n_t2_only} + 원핫 {X.shape[1]-25})")
print(f"샘플 수: {len(X):,}")

# ──────────────────────────────────────────────────────────────────────────
#  6. Hold-out 분리
# ──────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"학습: {len(X_train):,} / 테스트: {len(X_test):,}")

# ──────────────────────────────────────────────────────────────────────────
#  7. Optuna 100 trials
# ──────────────────────────────────────────────────────────────────────────
print("\n[Optuna 100 trials — 3-Fold CV on train]")

def objective(trial):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 400, 3000),
        "learning_rate":     trial.suggest_float("learning_rate", 0.003, 0.15, log=True),
        "max_depth":         trial.suggest_int("max_depth", 4, 12),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.4, 1.0),
        "min_child_weight":  trial.suggest_int("min_child_weight", 1, 30),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-5, 20.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-5, 20.0, log=True),
        "gamma":             trial.suggest_float("gamma", 0.0, 8.0),
        "max_delta_step":    trial.suggest_int("max_delta_step", 0, 5),
        "random_state": 42, "n_jobs": -1,
    }
    return cross_val_score(
        XGBRegressor(**params), X_train, y_train, cv=3, scoring="r2", n_jobs=-1
    ).mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100, show_progress_bar=True)

BEST = {**study.best_params, "random_state": 42, "n_jobs": -1}
print(f"\nOptuna 최적 3-Fold CV R²: {study.best_value:.4f}")
print(f"최적 파라미터: {json.dumps({k: round(v, 6) if isinstance(v, float) else v for k, v in BEST.items()}, indent=2)}")

# ──────────────────────────────────────────────────────────────────────────
#  8. 최종 모델 학습
# ──────────────────────────────────────────────────────────────────────────
print("\n[최종 모델 학습]")
final_model = XGBRegressor(**BEST, early_stopping_rounds=50, eval_metric="rmse")
final_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

# ──────────────────────────────────────────────────────────────────────────
#  9. 5-Fold CV R² (전체 데이터)
# ──────────────────────────────────────────────────────────────────────────
print("\n[5-Fold CV R² — 전체 데이터]")
cv_model  = XGBRegressor(**BEST)
kf        = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(cv_model, X, y, cv=kf, scoring="r2", n_jobs=-1)
print(f"  Fold별 R²: {[f'{s:.4f}' for s in cv_scores]}")
print(f"  5-Fold 평균: {cv_scores.mean():.4f}  (±{cv_scores.std():.4f})")

# ──────────────────────────────────────────────────────────────────────────
#  10. Hold-out 평가
# ──────────────────────────────────────────────────────────────────────────
y_pred   = final_model.predict(X_test)
r2_test  = r2_score(y_test, y_pred)
mae_log  = mean_absolute_error(y_test, y_pred)
mae_orig = mean_absolute_error(np.expm1(y_test), np.expm1(np.clip(y_pred, 0, None)))

print("\n" + "="*65)
print("  트랙 2 v2 최종 성능")
print("="*65)
print(f"  Hold-out R²:         {r2_test:.4f}   (목표: 0.80)")
print(f"  5-Fold CV R²:        {cv_scores.mean():.4f}  (±{cv_scores.std():.4f})")
print(f"  MAE (log 타깃):      {mae_log:.4f}")
print(f"  MAE (리뷰 수 원단위): {mae_orig:,.0f}")
print()
print(f"  [비교]  v1 R²: 0.7495  →  v2 R²: {r2_test:.4f}  "
      f"(Δ = {r2_test - 0.7495:+.4f})")
print("="*65)

# ──────────────────────────────────────────────────────────────────────────
#  11. 피처 중요도
# ──────────────────────────────────────────────────────────────────────────
importance = pd.Series(final_model.feature_importances_, index=X.columns)
top25 = importance.nlargest(25)
print("\n[피처 중요도 상위 25]")
for feat, imp in top25.items():
    bar = "█" * int(imp * 400)
    print(f"  {feat:<45} {imp:.4f}  {bar}")

# v5 신규 피처 vs 트랙 2 전용 피처 비교
print("\n[트랙 1 v5 신규 피처 — 트랙 2 내 기여도]")
v5_new = ["desc_length_norm","genre_count","category_count",
          "log_dev_game_count","log_pub_game_count","title_length_norm",
          "has_dlc","log_dlc_count","has_content_warning"]
for feat in v5_new:
    imp  = importance.get(feat, 0)
    rank = int((importance > imp).sum()) + 1
    bar  = "█" * int(imp * 400)
    print(f"  {feat:<35} {imp:.4f}  ({rank}위)  {bar}")

print("\n[트랙 2 전용 출시 후 피처]")
t2_feats = ["log_exposure_days","overall_review_pct",
            "log_recent_count","recent_review_pct","has_recent_reviews"]
for feat in t2_feats:
    imp  = importance.get(feat, 0)
    rank = int((importance > imp).sum()) + 1
    bar  = "█" * int(imp * 400)
    print(f"  {feat:<35} {imp:.4f}  ({rank}위)  {bar}")

# ──────────────────────────────────────────────────────────────────────────
#  12. 저장
# ──────────────────────────────────────────────────────────────────────────
joblib.dump(final_model, "marketscope_track2_v2_model.pkl")
with open("marketscope_track2_v2_features.json", "w", encoding="utf-8") as f:
    json.dump(list(X.columns), f, ensure_ascii=False, indent=2)
with open("marketscope_track2_v2_params.json", "w", encoding="utf-8") as f:
    json.dump(BEST, f, ensure_ascii=False, indent=2)

track2_meta = {
    "model_file":   "marketscope_track2_v2_model.pkl",
    "features_file":"marketscope_track2_v2_features.json",
    "params_file":  "marketscope_track2_v2_params.json",
    "r2_holdout":   round(float(r2_test), 4),
    "r2_cv5_mean":  round(float(cv_scores.mean()), 4),
    "r2_cv5_std":   round(float(cv_scores.std()), 4),
    "n_features":   X.shape[1],
    "n_samples":    len(X),
    "target":       "log1p(overall_review_count)",
    "optuna_best_cv3": round(float(study.best_value), 4),
}
with open("marketscope_track2_meta.json", "w", encoding="utf-8") as f:
    json.dump(track2_meta, f, ensure_ascii=False, indent=2)

print(f"\n저장 완료:")
print(f"  marketscope_track2_v2_model.pkl   ({X.shape[1]}개 피처)")
print(f"  marketscope_track2_v2_features.json")
print(f"  marketscope_track2_v2_params.json")
print(f"  marketscope_track2_meta.json")
