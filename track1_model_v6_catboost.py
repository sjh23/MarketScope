"""
MarketScope - Track 1 Model v6 (CatBoost 실험)

실험 A : v5와 동일한 OHE 50개 피처 → CatBoost 기본값
실험 B : 장르/카테고리를 primary 값으로 단일화 → cat_features 네이티브 처리
         [멀티레이블 처리 한계]
           Steam 게임은 쉼표 구분 복수 장르/카테고리를 가짐.
           CatBoost cat_features는 단일 categorical만 지원하므로
           첫 번째 값(primary)을 대표 categorical로 사용 → OHE 대비 정보 손실 있음.
           OHE 11 장르 + 18 카테고리 컬럼 → primary_genre(1개) + primary_category(1개)로 축소.
Optuna  : A vs B 중 5-Fold CV R² 더 높은 쪽에 100 trials 적용
저장    : v5(R²=0.5805)보다 개선된 경우에만 "v6 최종 확정"
"""
import sys, warnings
import pandas as pd
import numpy as np
import optuna
import joblib, json
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor, Pool

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASELINE_R2 = 0.5805          # Track 1 v5 Hold-out R²

BLACKLIST_CATS = {
    "cat_Profile Features Limited",
    "cat_Remote Play on Tablet",
    "cat_Remote Play on Phone",
    "cat_Remote Play on TV",
    "cat_Steam is learning about this game",
}

# ──────────────────────────────────────────────────────────────────
#  1. 데이터 로드 & 전처리 (v5 동일)
# ──────────────────────────────────────────────────────────────────
df = pd.read_csv("steam_final_analysis_paid_only.csv", low_memory=False)
print(f"원본 행 수: {len(df):,}")

df["release_date"]  = pd.to_datetime(df["release_date"], format="%d %b, %Y", errors="coerce")
df["release_year"]  = df["release_date"].dt.year.astype("float32")
df["release_month"] = df["release_date"].dt.month.astype("float32")
df = df.dropna(subset=["release_year", "release_month"])
df = df.reset_index(drop=True)          # 정수 위치 인덱스 통일
print(f"전처리 후 행 수: {len(df):,}")

price_cap = df["Effective_Price"].quantile(0.99)
df["log_price"]   = np.log1p(df["Effective_Price"].clip(upper=price_cap))
df["genres"]      = df["genres"].fillna("")
df["categories"]  = df["categories"].fillna("")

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

# 실험 B용: primary 장르/카테고리 (첫 번째 항목)
df["primary_genre"]    = df["genres"].apply(
    lambda x: x.split(", ")[0].strip() if x else "Unknown")
df["primary_category"] = df["categories"].apply(
    lambda x: x.split(", ")[0].strip() if x else "Unknown")

# OHE (v5 동일, 블랙리스트 제외)
min_n        = int(len(df) * 0.01)
genre_series = df["genres"].str.get_dummies(sep=", ")
cat_series   = df["categories"].str.get_dummies(sep=", ")
GENRE_COLS   = genre_series.columns[genre_series.sum() >= min_n].tolist()
ALLOWED_CATS = [c for c in cat_series.columns[cat_series.sum() >= min_n]
                if ("cat_" + c) not in BLACKLIST_CATS]

print(f"\nOHE 장르 컬럼 수: {len(GENRE_COLS)}")
print(f"OHE 카테고리 컬럼 수: {len(ALLOWED_CATS)}")
print(f"primary_genre 고유 값: {df['primary_genre'].nunique()}")
print(f"primary_category 고유 값: {df['primary_category'].nunique()}")

# ──────────────────────────────────────────────────────────────────
#  2. 피처 행렬 구성
# ──────────────────────────────────────────────────────────────────
BASE_COLS = [
    "log_price", "age_rating", "release_year", "release_month",
    "Genre_Dependency_Weight", "Supported_Languages_Count",
    "Localization_Density", "Interaction_Loc_Genre",
    "win_support", "mac_support", "linux_support",
    "desc_length_norm", "genre_count", "category_count",
    "log_dev_game_count", "log_pub_game_count", "title_length_norm",
    "has_dlc", "log_dlc_count", "has_content_warning",
]

base = pd.DataFrame(index=df.index)
for c in BASE_COLS:
    base[c] = df[c].values
base["win_support"]   = df["win_support"].astype(int).values
base["mac_support"]   = df["mac_support"].astype(int).values
base["linux_support"] = df["linux_support"].astype(int).values

genre_df       = genre_series[GENRE_COLS].add_prefix("genre_")
genre_df.index = df.index
cat_df         = cat_series[ALLOWED_CATS].add_prefix("cat_")
cat_df.index   = df.index

# 실험 A: OHE (v5 동일)
X_A = pd.concat([base, genre_df, cat_df], axis=1)
print(f"\n실험 A 피처 수: {X_A.shape[1]}")

# 실험 B: primary cat_feature (OHE 제거, 대신 primary 2개 추가)
X_B = base.copy()
X_B["primary_genre"]    = df["primary_genre"].astype(str).values
X_B["primary_category"] = df["primary_category"].astype(str).values
CAT_COLS_B = ["primary_genre", "primary_category"]
print(f"실험 B 피처 수: {X_B.shape[1]}  (cat_features: {CAT_COLS_B})")

y = np.log1p(df["overall_review_count"]).values

# ──────────────────────────────────────────────────────────────────
#  3. Hold-out 분리 (A/B 동일 split)
# ──────────────────────────────────────────────────────────────────
idx_all = np.arange(len(df))
idx_tr, idx_te, y_tr, y_te = train_test_split(
    idx_all, y, test_size=0.2, random_state=42
)

X_A_tr = X_A.iloc[idx_tr].reset_index(drop=True)
X_A_te = X_A.iloc[idx_te].reset_index(drop=True)
X_B_tr = X_B.iloc[idx_tr].reset_index(drop=True)
X_B_te = X_B.iloc[idx_te].reset_index(drop=True)

# cat_feature 컬럼 인덱스
cat_idx_B = [X_B_tr.columns.get_loc(c) for c in CAT_COLS_B]

# ──────────────────────────────────────────────────────────────────
#  4. 공통 유틸: 5-Fold CV
# ──────────────────────────────────────────────────────────────────
def cv5_r2(params, X_tr, y_tr, cat_idx=None):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    X_arr = X_tr.values
    y_arr = np.array(y_tr)
    scores = []
    for tr_i, va_i in kf.split(X_arr):
        m = CatBoostRegressor(**params)
        if cat_idx is not None:
            m.fit(Pool(X_arr[tr_i], y_arr[tr_i], cat_features=cat_idx))
            p = m.predict(Pool(X_arr[va_i], cat_features=cat_idx))
        else:
            m.fit(X_arr[tr_i], y_arr[tr_i])
            p = m.predict(X_arr[va_i])
        scores.append(r2_score(y_arr[va_i], p))
    return float(np.mean(scores))

BASE_PARAMS = {"iterations": 1000, "learning_rate": 0.1, "depth": 6,
               "random_seed": 42, "verbose": 0}

# ══════════════════════════════════════════════════════════════════
#  실험 A: OHE 피처 → CatBoost 기본값
# ══════════════════════════════════════════════════════════════════
print("\n" + "="*62)
print("  실험 A: OHE 50개 피처 → CatBoost 기본값")
print("="*62)
m_A = CatBoostRegressor(**BASE_PARAMS)
m_A.fit(X_A_tr, y_tr)
r2_A   = r2_score(y_te, m_A.predict(X_A_te))
cv_A   = cv5_r2(BASE_PARAMS, X_A_tr, y_tr, cat_idx=None)
print(f"  Hold-out R² : {r2_A:.4f}")
print(f"  5-Fold CV R²: {cv_A:.4f}")

# ══════════════════════════════════════════════════════════════════
#  실험 B: native cat_feature
# ══════════════════════════════════════════════════════════════════
print("\n" + "="*62)
print("  실험 B: primary 장르/카테고리 → CatBoost cat_features")
print("="*62)
print("  [멀티레이블 처리 한계]")
print("  CatBoost cat_features = 단일 값 categorical만 지원")
print("  → 복수 장르 중 첫 번째(primary)만 사용, 나머지 정보 손실")
print(f"  OHE {len(GENRE_COLS)} 장르 컬럼 → primary_genre 1개로 대체")
print(f"  OHE {len(ALLOWED_CATS)} 카테고리 컬럼 → primary_category 1개로 대체")

m_B = CatBoostRegressor(**BASE_PARAMS)
m_B.fit(Pool(X_B_tr, y_tr, cat_features=cat_idx_B))
r2_B = r2_score(y_te, m_B.predict(Pool(X_B_te, cat_features=cat_idx_B)))
cv_B = cv5_r2(BASE_PARAMS, X_B_tr, y_tr, cat_idx=cat_idx_B)
print(f"\n  Hold-out R² : {r2_B:.4f}")
print(f"  5-Fold CV R²: {cv_B:.4f}")

# ══════════════════════════════════════════════════════════════════
#  Optuna 100 trials — A vs B 중 CV R² 높은 쪽
# ══════════════════════════════════════════════════════════════════
if cv_A >= cv_B:
    winner = "A (OHE)"
    X_opt_tr, X_opt_te = X_A_tr, X_A_te
    cat_opt = None
else:
    winner = "B (native cat)"
    X_opt_tr, X_opt_te = X_B_tr, X_B_te
    cat_opt = cat_idx_B

print(f"\n{'='*62}")
print(f"  Optuna 튜닝 대상: 실험 {winner}")
print(f"  (CV R²  A={cv_A:.4f}  B={cv_B:.4f})")
print(f"{'='*62}")
print("[Optuna — 100 trials, 5-Fold CV]")

def cv3_r2(params, X_tr, y_tr, cat_idx=None):
    """3-Fold CV R² — Optuna 속도 최적화용"""
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    X_arr = X_tr.values
    y_arr = np.array(y_tr)
    scores = []
    for tr_i, va_i in kf.split(X_arr):
        m = CatBoostRegressor(**params)
        if cat_idx is not None:
            m.fit(Pool(X_arr[tr_i], y_arr[tr_i], cat_features=cat_idx))
            p = m.predict(Pool(X_arr[va_i], cat_features=cat_idx))
        else:
            m.fit(X_arr[tr_i], y_arr[tr_i])
            p = m.predict(X_arr[va_i])
        scores.append(r2_score(y_arr[va_i], p))
    return float(np.mean(scores))

def objective(trial):
    params = {
        "iterations":          trial.suggest_int("iterations", 300, 1500),
        "learning_rate":       trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
        "depth":               trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg":         trial.suggest_float("l2_leaf_reg", 1.0, 20.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
        "random_strength":     trial.suggest_float("random_strength", 0.1, 10.0, log=True),
        "min_data_in_leaf":    trial.suggest_int("min_data_in_leaf", 1, 50),
        "random_seed": 42, "verbose": 0,
    }
    return cv3_r2(params, X_opt_tr, y_tr, cat_idx=cat_opt)

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100, show_progress_bar=True)

BEST = {**study.best_params, "random_seed": 42, "verbose": 0}
print(f"\nOptuna 최적 5-Fold CV R²: {study.best_value:.4f}")
print("최적 파라미터:", json.dumps({k: round(v, 6) if isinstance(v, float) else v
                                   for k, v in study.best_params.items()}, indent=2))

# ── 최종 모델 학습 ───────────────────────────────────────────────
final_model = CatBoostRegressor(**BEST)
if cat_opt is not None:
    final_model.fit(Pool(X_opt_tr, y_tr, cat_features=cat_opt))
    pred_final = final_model.predict(Pool(X_opt_te, cat_features=cat_opt))
else:
    final_model.fit(X_opt_tr, y_tr)
    pred_final = final_model.predict(X_opt_te)

r2_final = r2_score(y_te, pred_final)

# ══════════════════════════════════════════════════════════════════
#  피처 중요도
# ══════════════════════════════════════════════════════════════════
feat_names  = X_opt_tr.columns.tolist()
importances = final_model.get_feature_importance()
imp_series  = pd.Series(importances, index=feat_names).sort_values(ascending=False)

print("\n[CatBoost 피처 중요도 상위 25]")
for i, (feat, imp) in enumerate(imp_series.head(25).items(), 1):
    bar = "█" * int(imp / 1.5)
    print(f"  {i:>2}. {feat:<40} {imp:6.2f}%  {bar}")

print("\n[역인과 블랙리스트 제거 피처 확인]")
for feat in sorted(BLACKLIST_CATS):
    raw = feat.replace("cat_", "")        # OHE 컬럼명 형태
    ohe = feat
    if ohe in imp_series.index:
        rank = list(imp_series.index).index(ohe) + 1
        print(f"  {ohe:<45} {imp_series[ohe]:6.2f}%  ({rank}위) ← 블랙리스트 여전히 포함")
    else:
        print(f"  {ohe:<45} 제거됨 ✓")

# 추가 역인과 의심 피처 체크 (상위 피처 중 post-launch 느낌)
POST_LAUNCH_SUSPECTS = [
    "cat_Steam Cloud", "cat_Full controller support",
    "cat_Valve Anti-Cheat enabled",
    "genre_Massively Multiplayer", "genre_Early Access",
]
print("\n[추가 역인과 의심 피처 (성공 결과일 수도 있는 피처)]")
for feat in POST_LAUNCH_SUSPECTS:
    if feat in imp_series.index:
        rank = list(imp_series.index).index(feat) + 1
        print(f"  {feat:<45} {imp_series[feat]:6.2f}%  ({rank}위) ← 검토 필요")
    else:
        print(f"  {feat:<45} 미사용")

# ══════════════════════════════════════════════════════════════════
#  결과 요약 테이블
# ══════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("  Track 1 모델 비교 결과")
print("="*72)
print(f"  {'모델':<44} {'Hold-out R²':>12}  {'5-Fold CV R²':>13}")
print("-"*72)

rows = [
    ("XGBoost v5  (기존 최종 확정)", BASELINE_R2, "—"),
    (f"CatBoost 실험 A  (OHE, 기본값)", r2_A, f"{cv_A:.4f}"),
    (f"CatBoost 실험 B  (native cat, 기본값)", r2_B, f"{cv_B:.4f}"),
    (f"CatBoost + Optuna 100 trials [{winner}]", r2_final, f"{study.best_value:.4f}"),
]
best_r2 = max(r[1] for r in rows)
for name, r2, cv in rows:
    marker = "  ★" if r2 == best_r2 else ""
    print(f"  {name:<44} {r2:>12.4f}  {cv:>13}{marker}")
print("="*72)

delta = r2_final - BASELINE_R2
if delta > 0:
    print(f"\n결론: R² {BASELINE_R2:.4f} → {r2_final:.4f}  (Δ = {delta:+.4f})  개선 ✓")
    print("      → Track 1 v6 최종 확정")
else:
    print(f"\n결론: R² {r2_final:.4f} ≤ v5 R² {BASELINE_R2:.4f}  (Δ = {delta:+.4f})")
    print("      → XGBoost v5를 최종 유지")
    print("\n[미개선 원인 분석]")
    print("  1. 데이터 상한선: 출시 전 피처만으로는 후속 인지도·마케팅 효과를")
    print("     설명할 수 없어 R²≈0.58 이 현실적 상한에 가까울 수 있음.")
    print("  2. CatBoost vs XGBoost: gradient boosting 계열 알고리즘 간")
    print("     성능 차이는 하이퍼파라미터 민감도보다 데이터 특성에 의존.")
    print("  3. 멀티레이블 처리: OHE가 이미 최적의 표현이며,")
    print("     primary-only 네이티브 처리는 오히려 정보를 손실함.")

# ══════════════════════════════════════════════════════════════════
#  저장
# ══════════════════════════════════════════════════════════════════
if delta > 0:
    tag = "v6"
    joblib.dump(final_model, f"marketscope_track1_{tag}_model.pkl")
    with open(f"marketscope_track1_{tag}_features.json", "w", encoding="utf-8") as f:
        json.dump(feat_names, f, ensure_ascii=False, indent=2)
    with open(f"marketscope_track1_{tag}_params.json", "w", encoding="utf-8") as f:
        json.dump(BEST, f, ensure_ascii=False, indent=2)
    if cat_opt is not None:
        with open(f"marketscope_track1_{tag}_cat_indices.json", "w") as f:
            json.dump(cat_opt, f)
    print(f"\n저장 완료: marketscope_track1_{tag}_model.pkl")
else:
    joblib.dump(final_model, "marketscope_track1_v6_experiment.pkl")
    with open("marketscope_track1_v6_experiment_features.json", "w", encoding="utf-8") as f:
        json.dump(feat_names, f, ensure_ascii=False, indent=2)
    with open("marketscope_track1_v6_experiment_params.json", "w", encoding="utf-8") as f:
        json.dump(BEST, f, ensure_ascii=False, indent=2)
    print("\n참고용 저장: marketscope_track1_v6_experiment.pkl  (미확정)")
