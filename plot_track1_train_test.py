import sys
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

sys.stdout.reconfigure(encoding="utf-8")

# ── 한글 폰트 설정 ─────────────────────────────────────────────
def get_korean_font():
    candidates = ["NanumGothic", "Malgun Gothic", "맑은 고딕",
                  "NanumBarunGothic", "AppleGothic", "Noto Sans KR"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    for f in fm.fontManager.ttflist:
        if any(k in f.name.lower() for k in ("nanum", "malgun", "gothic")):
            return f.name
    return None

font_name = get_korean_font()
if font_name:
    plt.rcParams["font.family"] = font_name
    print(f"사용 폰트: {font_name}")
plt.rcParams["axes.unicode_minus"] = False

# ── 모델 & 피처 목록 로드 ──────────────────────────────────────
model    = joblib.load("marketscope_track1_v5_model.pkl")
with open("marketscope_track1_v5_features.json", encoding="utf-8") as f:
    feature_cols = json.load(f)

# ── 데이터 전처리 (track1_model_v5.py와 동일) ─────────────────
BLACKLIST_CATS = {
    "cat_Profile Features Limited", "cat_Remote Play on Tablet",
    "cat_Remote Play on Phone", "cat_Remote Play on TV",
    "cat_Steam is learning about this game",
}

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

min_n        = int(len(df) * 0.01)
genre_series = df["genres"].str.get_dummies(sep=", ")
cat_series   = df["categories"].str.get_dummies(sep=", ")
GENRE_COLS   = genre_series.columns[genre_series.sum() >= min_n].tolist()
ALLOWED_CATS = [c for c in cat_series.columns[cat_series.sum() >= min_n]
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
}, index=df.index)

genre_df       = genre_series[GENRE_COLS].add_prefix("genre_"); genre_df.index = df.index
cat_df         = cat_series[ALLOWED_CATS].add_prefix("cat_");   cat_df.index   = df.index
X_all          = pd.concat([base, genre_df, cat_df], axis=1)
X_all          = X_all.reindex(columns=feature_cols, fill_value=0)
y_all          = np.log1p(df["overall_review_count"])

# ── 80/20 분리 ─────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42
)
n_train, n_test = len(X_train), len(X_test)

r2_train = r2_score(y_train, model.predict(X_train))
r2_test  = r2_score(y_test,  model.predict(X_test))
print(f"학습 R²: {r2_train:.4f}  /  테스트 R²: {r2_test:.4f}")
print(f"학습 샘플: {n_train:,}  /  테스트 샘플: {n_test:,}")

# ══════════════════════════════════════════════════════════════
#  그래프
# ══════════════════════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(14, 6), facecolor="white", layout="constrained",
    gridspec_kw={"width_ratios": [1.1, 0.9]}
)
fig.suptitle("트랙 1 v5 — 학습 / 테스트 성능 비교",
             fontsize=17, fontweight="bold", color="#1a1a2e")

# ── 왼쪽: R² 막대 비교 ─────────────────────────────────────────
TARGET_R2  = 0.75
bar_labels = ["학습 R²", "테스트 R²"]
bar_vals   = [r2_train, r2_test]
bar_colors = ["#2e86c1", "#1e8449"]

bars = ax1.bar([0, 1], bar_vals, color=bar_colors,
               edgecolor="white", linewidth=1.5, width=0.45, zorder=3)

# 막대 위 수치
for bar, val in zip(bars, bar_vals):
    ax1.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.008,
             f"{val:.4f}",
             ha="center", va="bottom",
             fontsize=14, fontweight="bold", color="#1a1a2e")

# 목표 기준선
ax1.axhline(y=TARGET_R2, color="#e74c3c", linewidth=1.8,
            linestyle="--", zorder=4, alpha=0.85)
ax1.text(1.38, TARGET_R2 + 0.006,
         f"목표 R² = {TARGET_R2}",
         fontsize=10, color="#c0392b", fontweight="bold", va="bottom")

# 과적합 갭 화살표
gap = r2_train - r2_test
mid_x = 0.5
ax1.annotate("", xy=(1.22, r2_test), xytext=(1.22, r2_train),
             arrowprops=dict(arrowstyle="<->", color="#888888", lw=1.5))
ax1.text(1.27, (r2_train + r2_test) / 2,
         f"갭\n{gap:.4f}",
         ha="left", va="center", fontsize=9.5, color="#555555")

ax1.set_title("학습 R²  vs  테스트 R²", fontsize=14, fontweight="bold", pad=12)
ax1.set_ylabel("R² 점수", fontsize=12, labelpad=8)
ax1.set_facecolor("white")
ax1.grid(axis="y", color="#e8e8e8", linewidth=0.9, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)
ax1.set_xlim(-0.5, 1.7)
ax1.set_ylim(0, 1.0)
ax1.set_xticks([0, 1])
ax1.set_xticklabels(bar_labels, fontsize=13)
ax1.tick_params(axis="y", labelsize=11)

# ── 오른쪽: 데이터 크기 도넛 차트 ─────────────────────────────
sizes  = [n_train, n_test]
colors = ["#2e86c1", "#1e8449"]
labels = [f"학습 데이터\n{n_train:,}개 (80%)",
          f"테스트 데이터\n{n_test:,}개 (20%)"]

wedges, texts = ax2.pie(
    sizes, colors=colors, startangle=90,
    wedgeprops=dict(width=0.52, edgecolor="white", linewidth=2.5),
)

# 범례 텍스트 (도넛 안쪽 중앙)
ax2.text(0, 0.12, f"전체\n{n_train+n_test:,}개",
         ha="center", va="center", fontsize=13, fontweight="bold",
         color="#1a1a2e")

# 범례
legend_patches = [
    plt.matplotlib.patches.Patch(facecolor=c, label=l)
    for c, l in zip(colors, labels)
]
ax2.legend(handles=legend_patches, loc="lower center",
           bbox_to_anchor=(0.5, -0.18), fontsize=11,
           frameon=False, ncol=1)

ax2.set_title("학습 / 테스트 데이터 크기", fontsize=14, fontweight="bold", pad=12)

fig.savefig("트랙1_v5_훈련테스트_비교.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("저장 완료: 트랙1_v5_훈련테스트_비교.png")
plt.close(fig)
