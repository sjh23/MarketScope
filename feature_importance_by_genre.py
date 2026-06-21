"""
RPG 태그 포함 게임 vs Action만(비RPG) 게임으로 나눠 각각 XGBoost 학습 후 피처 중요도 비교.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from train_xgboost_revenue import DATA_CSV, build_xy

OUT_DIR = Path(__file__).resolve().parent
COMPARE_PNG = OUT_DIR / "feature_importance_rpg_vs_action.png"
LOC_COL = "Localization_Density"

RANDOM_STATE = 42


def genre_masks(genres: pd.Series) -> tuple[pd.Series, pd.Series]:
    g = genres.fillna("").astype(str)
    rpg = g.str.contains(r"\bRPG\b", regex=True, case=False)
    action = g.str.contains(r"\bAction\b", regex=True, case=False)
    # Action 그룹: Action 포함이지만 RPG 태그는 없는 행 (RPG와 겹침 제거)
    action_only = action & ~rpg
    return rpg, action_only


def train_and_importance(
    X: pd.DataFrame,
    y: pd.Series,
    label: str,
) -> tuple[XGBRegressor, dict[str, float], float, float]:
    if len(X) < 200:
        raise ValueError(f"{label}: 유효 표본이 너무 적습니다 ({len(X)}).")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = XGBRegressor(
        n_estimators=600,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        early_stopping_rounds=40,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred)

    names = list(X.columns)
    imp = dict(zip(names, model.feature_importances_.tolist(), strict=True))
    return model, imp, r2, rmse


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    raw = pd.read_csv(DATA_CSV, low_memory=False)
    rpg_mask, action_mask = genre_masks(raw["genres"])

    X_all, y_all = build_xy(raw)
    rpg_ix = X_all.index.intersection(raw.loc[rpg_mask].index)
    act_ix = X_all.index.intersection(raw.loc[action_mask].index)

    X_rpg = X_all.loc[rpg_ix]
    y_rpg = y_all.loc[rpg_ix]
    X_act = X_all.loc[act_ix]
    y_act = y_all.loc[act_ix]

    print("=== 표본 수 (build_xy 유효 행 기준) ===")
    print(f"RPG 포함:   {len(X_rpg):,}")
    print(f"Action(비RPG): {len(X_act):,}")
    print(
        f"(참고) RPG 서브셋 Localization_Density 표준편차={X_rpg[LOC_COL].std():.3f}, "
        f"Genre_Dependency_Weight 표준편차={X_rpg['Genre_Dependency_Weight'].std():.3f}"
    )
    print(
        f"(참고) Action 서브셋 Localization_Density 표준편차={X_act[LOC_COL].std():.3f}, "
        f"Genre_Dependency_Weight 표준편차={X_act['Genre_Dependency_Weight'].std():.3f}"
    )

    _, imp_rpg, r2_r, rmse_r = train_and_importance(X_rpg, y_rpg, "RPG")
    _, imp_act, r2_a, rmse_a = train_and_importance(X_act, y_act, "Action")

    loc_r = imp_rpg.get(LOC_COL, 0.0)
    loc_a = imp_act.get(LOC_COL, 0.0)

    print("\n=== 테스트 성능 ===")
    print(f"RPG 그룹   — R²: {r2_r:.4f}, RMSE: {rmse_r:,.0f}")
    print(f"Action 그룹 — R²: {r2_a:.4f}, RMSE: {rmse_a:,.0f}")

    print(f"\n=== '{LOC_COL}' 피처 중요도 (XGBoost weight, 합=1) ===")
    print(f"RPG 그룹:   {loc_r:.6f}")
    print(f"Action 그룹: {loc_a:.6f}")
    if loc_a > 0:
        print(f"비율(RPG/Action): {loc_r / loc_a:.2f}x")
    else:
        print("비율: Action 그룹에서 중요도 0")

    # 상위 피처 요약
    def top5(d: dict[str, float]) -> list[tuple[str, float]]:
        return sorted(d.items(), key=lambda x: -x[1])[:5]

    print("\n=== RPG 그룹 피처 중요도 Top 5 ===")
    for name, v in top5(imp_rpg):
        print(f"  {name}: {v:.4f}")
    print("\n=== Action 그룹 피처 중요도 Top 5 ===")
    for name, v in top5(imp_act):
        print(f"  {name}: {v:.4f}")

    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans", "sans-serif"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["RPG 포함", "Action\n(비RPG)"], [loc_r, loc_a], color=["#6a51a3", "#2171b5"], width=0.55)
    ax.set_ylabel("Feature importance (weight)")
    ax.set_title("현지화 밀도(Localization_Density) — 장르별 모델 중요도")
    ax.set_ylim(0, max(loc_r, loc_a, 1e-6) * 1.25)
    plt.tight_layout()
    plt.savefig(COMPARE_PNG, dpi=150)
    plt.close()
    print(f"\n비교 그래프 저장: {COMPARE_PNG}")


if __name__ == "__main__":
    main()
