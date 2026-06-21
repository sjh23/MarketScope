"""
유료 데이터셋 기준:
1) 피처+타깃 상관행렬 히트맵 저장
2) 학습된 model.pkl로 테스트 세트 절대오차 상위 5% vs 나머지 비교
3) R² 70% 달성 관점에서 데이터에 없는 '리스크' 변수 후보 정리(텍스트)
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from train_xgboost_revenue import (
    DATA_CSV,
    FEATURE_LABEL_KO,
    MODEL_PKL,
    MODEL_PREDICTS_LOG1P_REVENUE,
    TARGET,
    build_xy,
)

OUT_DIR = Path(__file__).resolve().parent
CORR_PNG = OUT_DIR / "correlation_matrix_paid.png"
TOP5_ERROR_COMPARE_PNG = OUT_DIR / "top5_error_analysis_vs_others.png"
ERROR_GROUP_MEDIAN_METRICS = [
    "overall_review_count",
    "Effective_Price",
    "overall_review_%",
    "Localization_Density",
]
COLOR_TOP5 = "#E74C3C"  # 오차 상위 그룹
COLOR_REST = "#2980B9"  # 정상 그룹
RANDOM_STATE = 42
TEST_FRAC = 0.2
TOP_ERR_Q = 0.95  # 상위 5% = 오차 분포의 상위 꼬리


def short_label(name: str) -> str:
    return {
        "Market_Exposure_Days": "노출일",
        "Localization_Density": "Loc밀도",
        "Interaction_Loc_Genre": "Loc×장르",
        "Genre_Dependency_Weight": "장르W",
        "Supported_Languages_Count": "언어수",
        "overall_review_count": "리뷰수",
        "overall_review_%": "긍정%",
        "overall_positive_ratio": "긍정비율",
        "estimated_positive_reviews": "추정긍정",
        "recent_review_count": "최근리뷰",
        "recent_review_%": "최근긍정%",
        "dlc_available": "DLC",
        "age_rating": "연령",
        "awards": "awards",
        "win_support": "Win",
        "mac_support": "Mac",
        "linux_support": "Linux",
        "discount_pct": "할인%",
        TARGET: "추정매출",
        "Effective_Price": "유효가격",
    }.get(name, name[:12])


def plot_correlation_matrix(mat: pd.DataFrame, path: Path) -> None:
    corr = mat.corr(numeric_only=True)
    labels = [short_label(c) for c in corr.columns]
    n = len(corr)
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans", "sans-serif"]
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(n):
        for j in range(n):
            v = corr.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="black" if abs(v) < 0.5 else "white", fontsize=5)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.set_title("유료 게임 — 피처·타깃 상관행렬 (Pearson)", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_top5_error_median_comparison(
    meta: pd.DataFrame,
    hi_mask: pd.Series,
    path: Path,
) -> None:
    """절대오차 상위 5% vs 나머지 — 지정 지표 중앙값 그룹 막대 비교."""
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans", "sans-serif"]
    lo_mask = ~hi_mask
    n = len(ERROR_GROUP_MEDIAN_METRICS)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 5.2), squeeze=False)
    ax_row = axes[0]
    bar_x = np.array([0.0, 1.0])
    width = 0.5
    for ax, col in zip(ax_row, ERROR_GROUP_MEDIAN_METRICS):
        s_hi = pd.to_numeric(meta.loc[hi_mask, col], errors="coerce")
        s_lo = pd.to_numeric(meta.loc[lo_mask, col], errors="coerce")
        med_hi = float(np.nanmedian(s_hi))
        med_lo = float(np.nanmedian(s_lo))
        ax.bar(
            bar_x,
            [med_hi, med_lo],
            width,
            color=[COLOR_TOP5, COLOR_REST],
            edgecolor="white",
            linewidth=0.8,
        )
        ax.set_xticks(bar_x)
        ax.set_xticklabels(["Top 5%\nabs error", "Others"], fontsize=9)
        title = FEATURE_LABEL_KO.get(col, short_label(col))
        ax.set_title(title, fontsize=10)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useOffset=False)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)
        for xi, v in zip(bar_x, [med_hi, med_lo]):
            if np.isfinite(v):
                ax.text(
                    xi,
                    v,
                    f"{v:,.3g}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=0,
                )
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=COLOR_TOP5, ec="white"),
        plt.Rectangle((0, 0), 1, 1, fc=COLOR_REST, ec="white"),
    ]
    fig.legend(
        handles,
        ["Top 5% abs error", "Others"],
        loc="upper center",
        ncol=2,
        frameon=True,
        bbox_to_anchor=(0.5, 0.98),
    )
    fig.suptitle("Top 5% Error Analysis vs Others", fontsize=14, fontweight="bold", y=1.06)
    fig.text(
        0.5,
        0.01,
        "초대형 타이틀 및 무료 게임의 특이점",
        ha="center",
        fontsize=11,
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    raw = pd.read_csv(DATA_CSV, low_memory=False)
    X, y = build_xy(raw)

    # 상관행렬: 모델 피처 + 타깃 + (있으면) 유효가격
    mat = pd.concat([X, y.rename(TARGET)], axis=1)
    if "Effective_Price" in raw.columns:
        ep = pd.to_numeric(raw.loc[X.index, "Effective_Price"], errors="coerce")
        mat = pd.concat([mat, ep.rename("Effective_Price")], axis=1)
    mat = mat.dropna(axis=1, how="all")
    corr_full = mat.corr(numeric_only=True)
    if TARGET in corr_full.columns:
        s_tgt = corr_full[TARGET].drop(TARGET)
        order = s_tgt.abs().sort_values(ascending=False).index
        print("\n=== Estimated_Revenue 와 상관(|r|) 큰 순 (상위 8개) ===")
        for name in order[:8]:
            print(f"  {name}: r = {s_tgt.loc[name]:+.3f}")
    plot_correlation_matrix(mat, CORR_PNG)
    print(f"\n상관행렬 저장: {CORR_PNG}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_FRAC, random_state=RANDOM_STATE
    )
    model = joblib.load(MODEL_PKL)
    pred_raw = model.predict(X_test)
    pred = np.expm1(pred_raw) if MODEL_PREDICTS_LOG1P_REVENUE else pred_raw
    err = np.abs(pred - y_test.values)
    thresh = float(np.quantile(err, TOP_ERR_Q))
    hi = err >= thresh
    lo = ~hi

    meta = raw.loc[X_test.index].copy()
    meta["_abs_err"] = err
    meta["_pred"] = pred
    meta["_actual"] = y_test.values

    print("\n=== 테스트 세트 절대오차 상위 5% ===")
    print(f"테스트 행 수: {len(X_test):,}, 상위 5% 임계값 |오차| ≥ {thresh:,.0f} ({hi.sum():,}개)")

    def summarize(name: str, s_hi: pd.Series, s_lo: pd.Series) -> None:
        a = pd.to_numeric(s_hi, errors="coerce")
        b = pd.to_numeric(s_lo, errors="coerce")
        print(
            f"  {name}: 상위5% 중앙값={a.median():.4g}, 나머지 중앙값={b.median():.4g}"
        )

    summarize("Effective_Price", meta.loc[hi, "Effective_Price"], meta.loc[lo, "Effective_Price"])
    summarize("overall_review_count", meta.loc[hi, "overall_review_count"], meta.loc[lo, "overall_review_count"])
    summarize("overall_review_%", meta.loc[hi, "overall_review_%"], meta.loc[lo, "overall_review_%"])
    summarize("Market_Exposure_Days", meta.loc[hi, "Market_Exposure_Days"], meta.loc[lo, "Market_Exposure_Days"])
    summarize("Localization_Density", meta.loc[hi, "Localization_Density"], meta.loc[lo, "Localization_Density"])
    summarize("dlc_available", meta.loc[hi, "dlc_available"], meta.loc[lo, "dlc_available"])

    plot_top5_error_median_comparison(meta, hi, TOP5_ERROR_COMPARE_PNG)
    print(f"\n상위 5% 오차 vs 정상 그룹 중앙값 비교 그래프 저장: {TOP5_ERROR_COMPARE_PNG}")

    g_hi = meta.loc[hi, "genres"].fillna("").astype(str)
    f2p_rate = g_hi.str.contains("Free to Play", case=False).mean()
    early = g_hi.str.contains("Early Access", case=False).mean()
    print(f"\n  상위5% 장르 문자열에 'Free to Play' 포함 비율: {f2p_rate:.1%} (유료 필터 후 잔여)")
    print(f"  상위5% 장르 문자열에 'Early Access' 포함 비율: {early:.1%}")

    print("\n=== 오차 큰 쪽 특이점(요약) ===")
    print(
        "- 리뷰 수·추정매출 스케일이 나머지보다 크게 치우친 꼬리(대작/서비스형)에 가깝습니다.\n"
        "- 유효가격 대비 리뷰가 극단인 타이틀은 '가격 정보를 피처에 안 넣은' 설계와 충돌해 잔차가 커질 수 있습니다.\n"
        "- 최근 리뷰 vs 전체 리뷰 괴리(평판 급변)는 현재 피처로만으론 포착이 제한적입니다."
    )

    print("\n=== R² 70%+ 관점 — 데이터에 없는 '리스크' 변수 후보 ===")
    print(
        "1) 환불·구매 취소율, 플레이타임 대비 만족도(Steam 리뷰만으로는 분리 어려움)\n"
        "2) 동접·매출 추세(동시접속, 위시리스트, 가격 이력/번들·세일 빈도)\n"
        "3) 유저 지역·통화 믹스, 리전 가격 차별(단일 ₹ 가격만 있으면 분산 설명 한계)\n"
        "4) 멀티플레이 의존도·서버 수명, 치트/밸패로 인한 평점 폭락(리뷰 텍스트 미활용)\n"
        "5) 개발사 규모·마케팅 예산·IP 라이선스 비용(메타데이터 없음)\n"
        "6) 경쟁작 출시·장르 포화, 스토어 알고리즘 노출(외생 변수)\n"
        "7) 악성 리뷰 폭탄·정치/사회 이슈(정성 텍스트·시계열 리뷰 미사용)\n"
        "8) DLC/시즌패스 매출 비중(본편 가격만으로는 수익 구조 미반영)"
    )


if __name__ == "__main__":
    main()
