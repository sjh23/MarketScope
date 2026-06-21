"""
MarketScope - Step 1 Model v4 (G경로 + 장르별 모델)
G: 역인과 의심 카테고리 제거 + 순수 출시 전 변수만
   제거 목록:
     - cat_Profile Features Limited  (역인과 강의심, 중요도 33%)
     - cat_Remote Play on Tablet     (역인과 의심, 중요도 15%)
     - cat_Remote Play on Phone      (자동배정 의심)
     - cat_Remote Play on TV         (자동배정 의심)
     - cat_Steam is learning about this game  (출시 후 Steam 알고리즘 상태)
     - Market_Exposure_Days          (출시 후 경과일 — Track 1 불가)
     - awards                        (출시 후 누적)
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

# ─── 역인과 의심 / 출시 후 카테고리 블랙리스트 ──────────────────────────
BLACKLIST_CATS = {
    "cat_Profile Features Limited",
    "cat_Remote Play on Tablet",
    "cat_Remote Play on Phone",
    "cat_Remote Play on TV",
    "cat_Steam is learning about this game",
}

# ──────────────────────────────────────────────────────────────────────────
#  공통 전처리 함수
# ──────────────────────────────────────────────────────────────────────────
def build_features(df: pd.DataFrame,
                   genre_cols: list,
                   cat_cols: list) -> pd.DataFrame:
    """출시 전 변수만으로 피처 행렬 구성."""
    base = pd.DataFrame({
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
    }, index=df.index)

    # 장르 원핫 (미리 계산된 col 목록 사용)
    genre_matrix = df["genres"].str.get_dummies(sep=", ")[genre_cols].add_prefix("genre_")
    genre_matrix.index = df.index

    # 카테고리 원핫 (블랙리스트 제외)
    allowed_cats = [c for c in cat_cols if ("cat_" + c) not in BLACKLIST_CATS]
    cat_matrix = df["categories"].str.get_dummies(sep=", ")[allowed_cats].add_prefix("cat_")
    cat_matrix.index = df.index

    return pd.concat([base, genre_matrix, cat_matrix], axis=1)


def train_and_eval(X, y, params, label="모델"):
    """학습/테스트 분리 → 학습 → R² 반환."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    # params 안에 이미 random_state/n_jobs 포함 가능 → 중복 방지
    p = {k: v for k, v in params.items()
         if k not in ("early_stopping_rounds", "eval_metric")}
    m = XGBRegressor(**p, early_stopping_rounds=40, eval_metric="rmse")
    m.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
    y_pred = m.predict(X_te)
    r2  = r2_score(y_te, y_pred)
    mae = mean_absolute_error(y_te, y_pred)
    mae_orig = mean_absolute_error(np.expm1(y_te),
                                   np.expm1(np.clip(y_pred, 0, None)))
    print(f"  [{label}]  R²={r2:.4f}  MAE(log)={mae:.4f}  "
          f"MAE(리뷰수)={mae_orig:,.0f}  n={len(X):,}")
    return m, r2, mae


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

# 전체 기준 장르/카테고리 col 목록 (임계값 1%)
min_n = int(len(df) * 0.01)
genre_series = df["genres"].str.get_dummies(sep=", ")
cat_series   = df["categories"].str.get_dummies(sep=", ")
GENRE_COLS = genre_series.columns[genre_series.sum() >= min_n].tolist()
CAT_COLS   = cat_series.columns[cat_series.sum() >= min_n].tolist()

# 실제 적용 카테고리 (블랙리스트 제거)
ALLOWED_CAT_COLS = [c for c in CAT_COLS if ("cat_" + c) not in BLACKLIST_CATS]

print(f"장르 수: {len(GENRE_COLS)}, 카테고리 수(블랙리스트 제외): {len(ALLOWED_CAT_COLS)}")
print(f"제거된 카테고리: {[c for c in CAT_COLS if ('cat_'+c) in BLACKLIST_CATS]}")

# ──────────────────────────────────────────────────────────────────────────
#  2. 전체 피처 행렬 구성
# ──────────────────────────────────────────────────────────────────────────
X_all = build_features(df, GENRE_COLS, ALLOWED_CAT_COLS)
y_all = np.log1p(df["overall_review_count"])

print(f"\n전체 피처 수: {X_all.shape[1]}")
print(f"전체 샘플 수: {len(X_all):,}")

# ──────────────────────────────────────────────────────────────────────────
#  3. Optuna 튜닝 (전역 모델)
# ──────────────────────────────────────────────────────────────────────────
X_tr_g, X_te_g, y_tr_g, y_te_g = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42)

print("\n[Optuna 튜닝 — 40 trials]")

def objective(trial):
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 400, 1500),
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
    return cross_val_score(m, X_tr_g, y_tr_g, cv=3, scoring="r2", n_jobs=-1).mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=40, show_progress_bar=True)

BEST = study.best_params
BEST.update({"random_state": 42, "n_jobs": -1,
             "early_stopping_rounds": 40, "eval_metric": "rmse"})
print(f"\n최적 CV R²: {study.best_value:.4f}")

# ──────────────────────────────────────────────────────────────────────────
#  4. 전역 모델 최종 학습 & 평가
# ──────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  전역 Track-1 모델 (역인과 카테고리 제거)")
print("="*60)
global_model, global_r2, global_mae = train_and_eval(
    X_all, y_all, BEST, label="전역 모델"
)

# 피처 중요도
importance = pd.Series(global_model.feature_importances_, index=X_all.columns)
top20 = importance.nlargest(20)
print("\n[피처 중요도 상위 20]")
for feat, imp in top20.items():
    bar = "█" * int(imp * 500)
    print(f"  {feat:<45} {imp:.4f}  {bar}")

# ──────────────────────────────────────────────────────────────────────────
#  5. 장르별 모델
# ──────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  장르별 개별 모델 (최소 500 샘플)")
print("="*60)

# 장르 열 추가 (분기용)
genre_matrix_full = df["genres"].str.get_dummies(sep=", ")

genre_results = {}
GENRE_MIN_SAMPLES = 500

for genre in sorted(GENRE_COLS):
    if genre not in genre_matrix_full.columns:
        continue
    mask = genre_matrix_full[genre].astype(bool)
    df_g = df[mask].copy()
    if len(df_g) < GENRE_MIN_SAMPLES:
        print(f"  [{genre}] 샘플 부족 ({len(df_g)}개) — 스킵")
        continue

    # 해당 장르 서브셋에서 유효한 col만 재계산
    g_genre_cols = genre_matrix_full.loc[mask].columns[
        genre_matrix_full.loc[mask].sum() >= max(5, int(len(df_g)*0.01))
    ].tolist()
    g_cat_series = df_g["categories"].str.get_dummies(sep=", ")
    g_cat_cols = g_cat_series.columns[
        g_cat_series.sum() >= max(5, int(len(df_g)*0.01))
    ].tolist()
    g_cat_cols_allowed = [c for c in g_cat_cols if ("cat_"+c) not in BLACKLIST_CATS]

    X_g = build_features(df_g, g_genre_cols, g_cat_cols_allowed)
    y_g = np.log1p(df_g["overall_review_count"])

    # 장르별 모델은 전역 최적 파라미터 재사용 (n_jobs=-1 유지)
    genre_params = {k: v for k, v in BEST.items()}
    _, r2_g, _ = train_and_eval(X_g, y_g, genre_params, label=genre)
    genre_results[genre] = {"r2": r2_g, "n": len(df_g)}

# ──────────────────────────────────────────────────────────────────────────
#  6. 최종 비교 테이블
# ──────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  최종 R² 비교 테이블")
print("="*60)
print(f"  {'모델':<30} {'R²':>6}  {'샘플수':>8}")
print(f"  {'-'*30} {'-'*6}  {'-'*8}")
print(f"  {'[전역] Track-1':<30} {global_r2:>6.4f}  {len(X_all):>8,}")
for genre, res in sorted(genre_results.items(), key=lambda x: -x[1]["r2"]):
    bar = "█" * int(res["r2"] * 30)
    print(f"  {('[장르] ' + genre):<30} {res['r2']:>6.4f}  {res['n']:>8,}  {bar}")

# ──────────────────────────────────────────────────────────────────────────
#  7. 저장
# ──────────────────────────────────────────────────────────────────────────
joblib.dump(global_model, "marketscope_v4_global_model.pkl")
with open("marketscope_v4_features.json", "w", encoding="utf-8") as f:
    json.dump(list(X_all.columns), f, ensure_ascii=False, indent=2)
with open("marketscope_v4_genre_results.json", "w", encoding="utf-8") as f:
    json.dump(genre_results, f, ensure_ascii=False, indent=2)

print("\n저장 완료: marketscope_v4_global_model.pkl")
print(f"트랙 1 순수 출시 전 피처 수: {X_all.shape[1]}")
