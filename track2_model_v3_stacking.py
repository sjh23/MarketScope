"""
MarketScope - Track 2 Model v3 (2-Stage Stacking)

구조:
  Stage 1 : log_review_count 예측 (XGBoost, v2 최적 파라미터)
             → 5-Fold OOF 예측값 생성
  Stage 2 : overall_review_% (긍정 비율) 예측 (XGBoost, 별도 Optuna 30 trials)
             → overall_review_pct 피처 제외 후 학습
             → 5-Fold OOF 예측값 생성
  Meta    : [원본 55개 피처 + oof_stage1 + oof_stage2] → log_review_count 재예측
             (Optuna 30 trials, 5-Fold CV R² 검증)
  Stage 3 : Revenue = exp(predicted_count) × (predicted_ratio/100) × Effective_Price

핵심 논리:
  - Stage 1 OOF : "인기 잠재력 신호" — 모델이 예상하는 리뷰 수
  - Stage 2 OOF : "품질 신호" — 피처로 예측한 긍정 비율
  - Meta       : 두 신호의 불일치(예측 vs 실제)를 학습해 잔차 패턴 포착
"""
import sys, warnings, json
import pandas as pd
import numpy as np
import optuna
import joblib
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BLACKLIST_CATS = {
    "cat_Profile Features Limited", "cat_Remote Play on Tablet",
    "cat_Remote Play on Phone", "cat_Remote Play on TV",
    "cat_Steam is learning about this game",
}

# ──────────────────────────────────────────────────────────────────────────
#  1. 데이터 로드 (v2와 동일한 전처리)
# ──────────────────────────────────────────────────────────────────────────
df = pd.read_csv("steam_final_analysis_paid_only.csv", low_memory=False)
df["release_date"]  = pd.to_datetime(df["release_date"], format="%d %b, %Y", errors="coerce")
df["release_year"]  = df["release_date"].dt.year.astype("float32")
df["release_month"] = df["release_date"].dt.month.astype("float32")
df = df.dropna(subset=["release_year", "release_month"])

price_cap = df["Effective_Price"].quantile(0.99)
df["log_price"] = np.log1p(df["Effective_Price"].clip(upper=price_cap))
df["genres"]     = df["genres"].fillna("")
df["categories"] = df["categories"].fillna("")

desc_cap = df["about_description"].fillna("").str.len().quantile(0.99)
df["desc_length_norm"]   = df["about_description"].fillna("").str.len().clip(upper=desc_cap) / desc_cap
df["genre_count"]        = df["genres"].apply(lambda x: len([g for g in x.split(", ") if g]))
df["category_count"]     = df["categories"].apply(lambda x: len([c for c in x.split(", ") if c]))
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

exp_cap = df["Market_Exposure_Days"].quantile(0.99)
df["log_exposure_days"]  = np.log1p(df["Market_Exposure_Days"].clip(upper=exp_cap))
df["overall_review_pct"] = df["overall_review_%"]
df["has_recent_reviews"] = df["recent_review_count"].notna().astype(int)
df["log_recent_count"]   = np.log1p(df["recent_review_count"].fillna(0))
df["recent_review_pct"]  = df["recent_review_%"].fillna(df["overall_review_%"])

min_n = int(len(df) * 0.01)
genre_series     = df["genres"].str.get_dummies(sep=", ")
cat_series       = df["categories"].str.get_dummies(sep=", ")
GENRE_COLS       = genre_series.columns[genre_series.sum() >= min_n].tolist()
ALLOWED_CAT_COLS = [c for c in cat_series.columns[cat_series.sum() >= min_n]
                    if ("cat_" + c) not in BLACKLIST_CATS]

base = pd.DataFrame({
    "log_price": df["log_price"].values, "age_rating": df["age_rating"].values,
    "release_year": df["release_year"].values, "release_month": df["release_month"].values,
    "Genre_Dependency_Weight": df["Genre_Dependency_Weight"].values,
    "Supported_Languages_Count": df["Supported_Languages_Count"].values,
    "Localization_Density": df["Localization_Density"].values,
    "Interaction_Loc_Genre": df["Interaction_Loc_Genre"].values,
    "win_support": df["win_support"].astype(int).values,
    "mac_support": df["mac_support"].astype(int).values,
    "linux_support": df["linux_support"].astype(int).values,
    "desc_length_norm": df["desc_length_norm"].values,
    "genre_count": df["genre_count"].values,
    "category_count": df["category_count"].values,
    "log_dev_game_count": df["log_dev_game_count"].values,
    "log_pub_game_count": df["log_pub_game_count"].values,
    "title_length_norm": df["title_length_norm"].values,
    "has_dlc": df["has_dlc"].values, "log_dlc_count": df["log_dlc_count"].values,
    "has_content_warning": df["has_content_warning"].values,
    "log_exposure_days": df["log_exposure_days"].values,
    "overall_review_pct": df["overall_review_pct"].values,
    "log_recent_count": df["log_recent_count"].values,
    "recent_review_pct": df["recent_review_pct"].values,
    "has_recent_reviews": df["has_recent_reviews"].values,
}, index=df.index)
genre_df = genre_series[GENRE_COLS].add_prefix("genre_"); genre_df.index = df.index
cat_df   = cat_series[ALLOWED_CAT_COLS].add_prefix("cat_"); cat_df.index = df.index

X = pd.concat([base, genre_df, cat_df], axis=1)
y_review   = np.log1p(df["overall_review_count"])          # Stage 1 & Meta 타깃
y_positive = df["overall_review_pct"].values               # Stage 2 타깃 (0~100)

# Stage 2 전용 피처: overall_review_pct 제외 (타깃이므로)
X_s2 = X.drop(columns=["overall_review_pct"])

print(f"피처 수 — Stage1/Meta: {X.shape[1]}, Stage2: {X_s2.shape[1]}")
print(f"샘플 수: {len(X):,}")

# ──────────────────────────────────────────────────────────────────────────
#  2. Stage 1 파라미터 로드 (v2 최적값)
# ──────────────────────────────────────────────────────────────────────────
with open("marketscope_track2_v2_params.json", encoding="utf-8") as f:
    v2_params = json.load(f)
# early_stopping_rounds/eval_metric은 OOF 루프에서 사용 안 함
S1_PARAMS = {k: v for k, v in v2_params.items()
             if k not in ("early_stopping_rounds", "eval_metric")}

# ──────────────────────────────────────────────────────────────────────────
#  3. Stage 2 Optuna 튜닝 (긍정 비율 모델, 30 trials)
# ──────────────────────────────────────────────────────────────────────────
print("\n[Stage 2 Optuna — 긍정 비율 모델, 30 trials]")
X_tr_s2, X_te_s2, y_tr_s2, y_te_s2 = train_test_split(
    X_s2, y_positive, test_size=0.2, random_state=42)

def obj_s2(trial):
    p = {
        "n_estimators":     trial.suggest_int("n_estimators", 400, 2000),
        "learning_rate":    trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
        "max_depth":        trial.suggest_int("max_depth", 4, 10),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "random_state": 42, "n_jobs": -1,
    }
    return cross_val_score(XGBRegressor(**p), X_tr_s2, y_tr_s2,
                           cv=3, scoring="r2", n_jobs=-1).mean()

s2_study = optuna.create_study(direction="maximize")
s2_study.optimize(obj_s2, n_trials=30, show_progress_bar=True)
S2_PARAMS = {**s2_study.best_params, "random_state": 42, "n_jobs": -1}
print(f"Stage 2 Optuna 최적 CV R²: {s2_study.best_value:.4f}")

# ──────────────────────────────────────────────────────────────────────────
#  4. 5-Fold OOF 생성 (Stage 1 & Stage 2)
# ──────────────────────────────────────────────────────────────────────────
print("\n[5-Fold OOF 생성 — Stage 1 (리뷰 수) & Stage 2 (긍정 비율)]")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_s1 = np.zeros(len(X))
oof_s2 = np.zeros(len(X))

for fold, (tr_idx, va_idx) in enumerate(kf.split(X), 1):
    X_tr,    X_va    = X.iloc[tr_idx],    X.iloc[va_idx]
    X_tr_s2_, X_va_s2_ = X_s2.iloc[tr_idx], X_s2.iloc[va_idx]
    y_tr_r,  y_va_r  = y_review.iloc[tr_idx], y_review.iloc[va_idx]
    y_tr_p,  y_va_p  = y_positive[tr_idx],    y_positive[va_idx]

    # Stage 1: 리뷰 수
    m1 = XGBRegressor(**S1_PARAMS)
    m1.fit(X_tr, y_tr_r)
    oof_s1[va_idx] = m1.predict(X_va)

    # Stage 2: 긍정 비율
    m2 = XGBRegressor(**S2_PARAMS)
    m2.fit(X_tr_s2_, y_tr_p)
    oof_s2[va_idx] = m2.predict(X_va_s2_)

    r2_s1 = r2_score(y_va_r, oof_s1[va_idx])
    r2_s2 = r2_score(y_va_p, oof_s2[va_idx])
    print(f"  Fold {fold} — Stage1 R²={r2_s1:.4f}  Stage2 R²={r2_s2:.4f}")

print()
print(f"  Stage 1 전체 OOF R²: {r2_score(y_review, oof_s1):.4f}  (리뷰 수)")
print(f"  Stage 2 전체 OOF R²: {r2_score(y_positive, oof_s2):.4f}  (긍정 비율 %)")

# ──────────────────────────────────────────────────────────────────────────
#  5. Meta 피처 구성 (원본 + OOF)
# ──────────────────────────────────────────────────────────────────────────
X_meta = X.copy()
X_meta["oof_s1_review_count"]    = oof_s1   # Stage 1 OOF
X_meta["oof_s2_positive_ratio"]  = oof_s2   # Stage 2 OOF

print(f"\nMeta 피처 수: {X_meta.shape[1]}  (원본 {X.shape[1]} + OOF 2)")

# ──────────────────────────────────────────────────────────────────────────
#  6. Meta 모델 Optuna 튜닝 (30 trials)
# ──────────────────────────────────────────────────────────────────────────
X_meta_tr, X_meta_te, y_meta_tr, y_meta_te = train_test_split(
    X_meta, y_review, test_size=0.2, random_state=42)

print("\n[Meta 모델 Optuna — 30 trials]")

def obj_meta(trial):
    p = {
        "n_estimators":      trial.suggest_int("n_estimators", 200, 1500),
        "learning_rate":     trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
        "max_depth":         trial.suggest_int("max_depth", 3, 8),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight":  trial.suggest_int("min_child_weight", 1, 20),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 20.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 20.0, log=True),
        "random_state": 42, "n_jobs": -1,
    }
    return cross_val_score(XGBRegressor(**p), X_meta_tr, y_meta_tr,
                           cv=3, scoring="r2", n_jobs=-1).mean()

meta_study = optuna.create_study(direction="maximize")
meta_study.optimize(obj_meta, n_trials=30, show_progress_bar=True)
META_PARAMS = {**meta_study.best_params, "random_state": 42, "n_jobs": -1}
print(f"Meta Optuna 최적 CV(3-Fold) R²: {meta_study.best_value:.4f}")

# ──────────────────────────────────────────────────────────────────────────
#  7. 최종 Meta 모델 학습 & Hold-out 평가
# ──────────────────────────────────────────────────────────────────────────
print("\n[최종 Meta 모델 학습]")
meta_final = XGBRegressor(**META_PARAMS, early_stopping_rounds=40, eval_metric="rmse")
meta_final.fit(X_meta_tr, y_meta_tr,
               eval_set=[(X_meta_te, y_meta_te)], verbose=False)

y_pred_meta = meta_final.predict(X_meta_te)
r2_meta     = r2_score(y_meta_te, y_pred_meta)
mae_log     = mean_absolute_error(y_meta_te, y_pred_meta)
mae_orig    = mean_absolute_error(np.expm1(y_meta_te),
                                   np.expm1(np.clip(y_pred_meta, 0, None)))

# ──────────────────────────────────────────────────────────────────────────
#  8. 5-Fold CV R² (Meta 모델, 전체 데이터)
# ──────────────────────────────────────────────────────────────────────────
print("\n[5-Fold CV R² — Meta 모델, 전체 데이터]")
cv_meta = XGBRegressor(**META_PARAMS)
cv_scores = cross_val_score(cv_meta, X_meta, y_review, cv=kf, scoring="r2", n_jobs=-1)
print(f"  Fold별 R²: {[f'{s:.4f}' for s in cv_scores]}")
print(f"  5-Fold 평균: {cv_scores.mean():.4f}  (±{cv_scores.std():.4f})")

# ──────────────────────────────────────────────────────────────────────────
#  9. Stage 3 — 매출 예측 공식 검증
# ──────────────────────────────────────────────────────────────────────────
print("\n[Stage 3 — 매출 예측 공식 검증]")

# 전체 데이터에서 Stage 1 & 2 최종 모델 학습
full_s1 = XGBRegressor(**S1_PARAMS)
full_s1.fit(X, y_review)

full_s2 = XGBRegressor(**S2_PARAMS)
full_s2.fit(X_s2, y_positive)

# 테스트셋 예측
_, X_te_full, _, _ = train_test_split(X, y_review, test_size=0.2, random_state=42)
pred_review_log  = full_s1.predict(X_te_full)
pred_review_cnt  = np.expm1(np.clip(pred_review_log, 0, None))

X_te_s2_full = X_te_full.drop(columns=["overall_review_pct"])
pred_positive_pct = full_s2.predict(X_te_s2_full).clip(0, 100)

# 매출 공식: 리뷰 수 × 긍정 비율 × 가격 × 보정계수
# Estimated_Revenue = review_count × positive_pct/100 × price (원시 공식)
# 기존 df의 Estimated_Revenue와 비교
te_indices = X_te_full.index
actual_revenue  = df.loc[te_indices, "Estimated_Revenue"].values
price_te        = df.loc[te_indices, "Effective_Price"].values

predicted_revenue = pred_review_cnt * (pred_positive_pct / 100) * price_te

# 매출 예측 R² (로그 스케일로 평가)
valid = actual_revenue > 0
r2_revenue = r2_score(np.log1p(actual_revenue[valid]),
                       np.log1p(predicted_revenue[valid]))
mae_revenue = mean_absolute_error(actual_revenue[valid], predicted_revenue[valid])

print(f"  매출 공식: 예측리뷰수 × 긍정비율 × 가격")
print(f"  Stage 3 R² (log 매출):  {r2_revenue:.4f}")
print(f"  Stage 3 MAE (매출 원단위): {mae_revenue:,.0f} ₹")

# ──────────────────────────────────────────────────────────────────────────
#  10. 최종 성능 요약
# ──────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  2-Stage Stacking 최종 성능 요약")
print("="*65)
print(f"  Stage 1  리뷰 수 OOF R²:     {r2_score(y_review, oof_s1):.4f}  (v2 단독)")
print(f"  Stage 2  긍정 비율 OOF R²:   {r2_score(y_positive, oof_s2):.4f}  (새 모델)")
print(f"  Meta     Hold-out R²:        {r2_meta:.4f}  (목표: 0.80)")
print(f"  Meta     5-Fold CV R²:       {cv_scores.mean():.4f}  (±{cv_scores.std():.4f})")
print(f"  Stage 3  매출 예측 R²:       {r2_revenue:.4f}  (log 스케일)")
print(f"  MAE (리뷰 수 원단위):         {mae_orig:,.0f}개")
print()
print(f"  [비교]  v2 R²: 0.7885  →  v3 Meta R²: {r2_meta:.4f}  "
      f"(Δ = {r2_meta - 0.7885:+.4f})")
print("="*65)

# 피처 중요도 (Meta 모델 상위 20)
importance = pd.Series(meta_final.feature_importances_, index=X_meta.columns)
top20 = importance.nlargest(20)
print("\n[Meta 모델 피처 중요도 상위 20]")
for feat, imp in top20.items():
    bar = "█" * int(imp * 400)
    print(f"  {feat:<45} {imp:.4f}  {bar}")

# OOF 피처 중요도 확인
print("\n[OOF 피처 기여도]")
for feat in ["oof_s1_review_count", "oof_s2_positive_ratio"]:
    imp  = importance.get(feat, 0)
    rank = int((importance > imp).sum()) + 1
    bar  = "█" * int(imp * 400)
    print(f"  {feat:<40} {imp:.4f}  ({rank}위)  {bar}")

# ──────────────────────────────────────────────────────────────────────────
#  11. 저장
# ──────────────────────────────────────────────────────────────────────────
joblib.dump(full_s1,    "marketscope_track2_v3_stage1_model.pkl")
joblib.dump(full_s2,    "marketscope_track2_v3_stage2_model.pkl")
joblib.dump(meta_final, "marketscope_track2_v3_meta_model.pkl")

with open("marketscope_track2_v3_features_s1.json", "w", encoding="utf-8") as f:
    json.dump(list(X.columns), f, ensure_ascii=False, indent=2)
with open("marketscope_track2_v3_features_s2.json", "w", encoding="utf-8") as f:
    json.dump(list(X_s2.columns), f, ensure_ascii=False, indent=2)
with open("marketscope_track2_v3_features_meta.json", "w", encoding="utf-8") as f:
    json.dump(list(X_meta.columns), f, ensure_ascii=False, indent=2)

meta_info = {
    "r2_stage1_oof":    round(float(r2_score(y_review, oof_s1)), 4),
    "r2_stage2_oof":    round(float(r2_score(y_positive, oof_s2)), 4),
    "r2_meta_holdout":  round(float(r2_meta), 4),
    "r2_meta_cv5_mean": round(float(cv_scores.mean()), 4),
    "r2_meta_cv5_std":  round(float(cv_scores.std()), 4),
    "r2_stage3_revenue": round(float(r2_revenue), 4),
}
with open("marketscope_track2_v3_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta_info, f, ensure_ascii=False, indent=2)

print(f"\n저장 완료 (Stage1 / Stage2 / Meta 모델 각각)")
