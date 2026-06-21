"""
MarketScope - Track 1 Model v5 (R² 0.60 목표)
v4 피처(41개) + 신규 9개 = 최대 50개

신규 피처 매핑:
  요청 1. 게임 설명 길이  → desc_length (about_description 글자 수, CSV 상 최대 342자)
  요청 2. 스크린샷 수     → 데이터 없음, category_count(스토어 완성도 프록시)로 대체
  요청 3. 태그 수         → genre_count + category_count (Steam 태그 구조 프록시)
  요청 4. 지원 언어 수    → Supported_Languages_Count (v4에 이미 존재)
  요청 5. 업데이트 횟수   → 데이터 없음, log_dev_game_count(개발사 경험치 프록시)로 대체
  요청 6. 게임 이름 길이  → title_length

추가 고효율 피처:
  - has_dlc / log_dlc_count  (DLC 보유 여부 및 수량 → 개발자 투자 신호)
  - has_content_warning       (성인 콘텐츠 경고 존재 여부)
  - log_dev_game_count        (개발사 카탈로그 규모 → 경험/인지도 프록시)
  - log_pub_game_count        (퍼블리셔 카탈로그 규모 → 유통력 프록시)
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

BLACKLIST_CATS = {
    "cat_Profile Features Limited",
    "cat_Remote Play on Tablet",
    "cat_Remote Play on Phone",
    "cat_Remote Play on TV",
    "cat_Steam is learning about this game",
}

# ──────────────────────────────────────────────────────────────────────────
#  1. 데이터 로드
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
#  2. 신규 피처 생성
# ──────────────────────────────────────────────────────────────────────────

# (요청 1) 게임 설명 길이
df["desc_length"] = df["about_description"].fillna("").str.len()
# 상위 1% 캡핑 후 정규화 (0~1)
desc_cap = df["desc_length"].quantile(0.99)
df["desc_length_norm"] = df["desc_length"].clip(upper=desc_cap) / desc_cap

# (요청 2 대체 + 요청 3) 장르 수 / 카테고리 수 (태그/스크린샷 프록시)
df["genre_count"]    = df["genres"].apply(lambda x: len([g for g in x.split(", ") if g]))
df["category_count"] = df["categories"].apply(lambda x: len([c for c in x.split(", ") if c]))

# (요청 5 대체) 개발사/퍼블리셔 카탈로그 규모
dev_cnt = df["developer"].value_counts()
pub_cnt = df["publisher"].value_counts()
df["log_dev_game_count"] = np.log1p(df["developer"].map(dev_cnt).fillna(1))
df["log_pub_game_count"] = np.log1p(df["publisher"].map(pub_cnt).fillna(1))

# (요청 6) 게임 이름 길이
df["title_length"] = df["title"].str.len()
title_cap = df["title_length"].quantile(0.99)
df["title_length_norm"] = df["title_length"].clip(upper=title_cap) / title_cap

# DLC 보유 (has_dlc / log_dlc_count)
df["has_dlc"]       = (df["dlc_available"] > 0).astype(int)
dlc_cap = df["dlc_available"].quantile(0.99)
df["log_dlc_count"] = np.log1p(df["dlc_available"].clip(upper=dlc_cap))

# 성인 콘텐츠 경고 존재 여부
df["has_content_warning"] = df["content_descriptor"].notna().astype(int)

print("\n[신규 피처 기술 통계]")
new_cols = ["desc_length_norm", "genre_count", "category_count",
            "log_dev_game_count", "log_pub_game_count",
            "title_length_norm", "has_dlc", "log_dlc_count", "has_content_warning"]
for c in new_cols:
    print(f"  {c:<30}  mean={df[c].mean():.3f}  std={df[c].std():.3f}  "
          f"min={df[c].min():.2f}  max={df[c].max():.2f}")

# ──────────────────────────────────────────────────────────────────────────
#  3. 장르/카테고리 원핫 (v4 동일, 1% 임계값, 블랙리스트 제외)
# ──────────────────────────────────────────────────────────────────────────
min_n = int(len(df) * 0.01)
genre_series = df["genres"].str.get_dummies(sep=", ")
cat_series   = df["categories"].str.get_dummies(sep=", ")
GENRE_COLS       = genre_series.columns[genre_series.sum() >= min_n].tolist()
ALLOWED_CAT_COLS = [c for c in cat_series.columns[cat_series.sum() >= min_n]
                    if ("cat_" + c) not in BLACKLIST_CATS]

# ──────────────────────────────────────────────────────────────────────────
#  4. 피처 행렬 구성
# ──────────────────────────────────────────────────────────────────────────
base = pd.DataFrame({
    # ── v4 기존 피처 ──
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
    # ── 신규 피처 ──
    "desc_length_norm":          df["desc_length_norm"].values,
    "genre_count":               df["genre_count"].values,
    "category_count":            df["category_count"].values,
    "log_dev_game_count":        df["log_dev_game_count"].values,
    "log_pub_game_count":        df["log_pub_game_count"].values,
    "title_length_norm":         df["title_length_norm"].values,
    "has_dlc":                   df["has_dlc"].values,
    "log_dlc_count":             df["log_dlc_count"].values,
    "has_content_warning":       df["has_content_warning"].values,
}, index=df.index)

genre_df         = genre_series[GENRE_COLS].add_prefix("genre_")
genre_df.index   = df.index
cat_df           = cat_series[ALLOWED_CAT_COLS].add_prefix("cat_")
cat_df.index     = df.index

X = pd.concat([base, genre_df, cat_df], axis=1)
y = np.log1p(df["overall_review_count"])

n_new = X.shape[1] - 41
print(f"\n총 피처 수: {X.shape[1]}  (v4 기존 41 + 신규 {n_new})")
print(f"샘플 수: {len(X):,}")

# ──────────────────────────────────────────────────────────────────────────
#  5. Hold-out 분리
# ──────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ──────────────────────────────────────────────────────────────────────────
#  6. Optuna 튜닝 (50 trials)
# ──────────────────────────────────────────────────────────────────────────
print("\n[Optuna 튜닝 — 50 trials]")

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
    return cross_val_score(
        XGBRegressor(**params), X_train, y_train, cv=3, scoring="r2", n_jobs=-1
    ).mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50, show_progress_bar=True)

BEST = {**study.best_params, "random_state": 42, "n_jobs": -1}
print(f"\nOptuna 최적 CV(3-Fold) R²: {study.best_value:.4f}")

# ──────────────────────────────────────────────────────────────────────────
#  7. 최종 모델 학습
# ──────────────────────────────────────────────────────────────────────────
print("\n[최종 모델 학습]")
final_model = XGBRegressor(**BEST, early_stopping_rounds=40, eval_metric="rmse")
final_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

# ──────────────────────────────────────────────────────────────────────────
#  8. 평가
# ──────────────────────────────────────────────────────────────────────────
y_pred   = final_model.predict(X_test)
r2_test  = r2_score(y_test, y_pred)
mae_log  = mean_absolute_error(y_test, y_pred)
mae_orig = mean_absolute_error(np.expm1(y_test), np.expm1(np.clip(y_pred, 0, None)))

# 3-Fold CV (최종 확인)
cv_scores = cross_val_score(
    XGBRegressor(**BEST), X, y, cv=3, scoring="r2", n_jobs=-1
)

print("\n" + "="*60)
print("  Track 1 v5 최종 성능")
print("="*60)
print(f"  Hold-out R²:        {r2_test:.4f}   (목표: 0.60 이상)")
print(f"  3-Fold CV R²:       {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
print(f"  MAE (log 타깃):     {mae_log:.4f}")
print(f"  MAE (리뷰 수):      {mae_orig:,.0f}")
print()
print(f"  [비교]  v4 R²: 0.4616  →  v5 R²: {r2_test:.4f}  "
      f"(Δ = {r2_test - 0.4616:+.4f})")
print("="*60)

# ──────────────────────────────────────────────────────────────────────────
#  9. 피처 중요도
# ──────────────────────────────────────────────────────────────────────────
importance = pd.Series(final_model.feature_importances_, index=X.columns)
top25 = importance.nlargest(25)
print("\n[피처 중요도 상위 25]")
for feat, imp in top25.items():
    bar = "█" * int(imp * 400)
    print(f"  {feat:<40} {imp:.4f}  {bar}")

# 신규 피처만 따로
print("\n[신규 피처 중요도 및 순위]")
for feat in new_cols:
    imp  = importance.get(feat, 0)
    rank = int((importance > imp).sum()) + 1
    bar  = "█" * int(imp * 400)
    print(f"  {feat:<30} {imp:.4f}  ({rank}위)  {bar}")

# ──────────────────────────────────────────────────────────────────────────
#  10. 저장
# ──────────────────────────────────────────────────────────────────────────
joblib.dump(final_model, "marketscope_track1_v5_model.pkl")
with open("marketscope_track1_v5_features.json", "w", encoding="utf-8") as f:
    json.dump(list(X.columns), f, ensure_ascii=False, indent=2)
with open("marketscope_track1_v5_params.json", "w", encoding="utf-8") as f:
    json.dump(BEST, f, ensure_ascii=False, indent=2)

print(f"\n저장 완료: marketscope_track1_v5_model.pkl  ({X.shape[1]}개 피처)")
