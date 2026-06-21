import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

sys.stdout.reconfigure(encoding="utf-8")

# ── 한글 폰트 설정 ──────────────────────────────────────────────
def get_korean_font():
    candidates = [
        "NanumGothic", "Malgun Gothic", "맑은 고딕",
        "NanumBarunGothic", "AppleGothic", "Noto Sans KR",
    ]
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
else:
    print("경고: 한글 폰트를 찾지 못했습니다. 기본 폰트 사용")
plt.rcParams["axes.unicode_minus"] = False

# ── 데이터 로드 ───────────────────────────────────────────────
df = pd.read_csv("steam_final_analysis_paid_only.csv", low_memory=False)
df = df.dropna(subset=["age_rating", "overall_review_count"])
df["log_review"] = np.log1p(df["overall_review_count"])

age_order  = sorted(df["age_rating"].unique())
age_labels = {0: "일반(0)", 1: "성인(1)"}

# ══════════════════════════════════════════════════════════════
#  그래프 1: 연령 등급 분포 막대그래프
# ══════════════════════════════════════════════════════════════
counts      = df["age_rating"].value_counts().reindex(age_order).fillna(0).astype(int)
tick_lbl_1  = [age_labels.get(int(a), str(int(a))) for a in age_order]
bar_colors  = plt.cm.Blues(np.linspace(0.4, 0.85, len(age_order)))

fig1, ax1 = plt.subplots(figsize=(10, 6), facecolor="white", layout="constrained")

x_pos = [0, 1]
bars = ax1.bar(
    x_pos, counts.values,
    color=bar_colors, edgecolor="white", linewidth=1.5, zorder=3,
    width=0.35,
)

for bar, cnt in zip(bars, counts.values):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + counts.max() * 0.015,
        f"{cnt:,}개",
        ha="center", va="bottom",
        fontsize=13, fontweight="bold", color="#333333",
    )

ax1.set_title("연령 등급 분포", fontsize=18, fontweight="bold", pad=16)
ax1.set_xlabel("연령 등급", fontsize=14, labelpad=10)
ax1.set_ylabel("게임 수", fontsize=14, labelpad=10)
ax1.set_facecolor("white")
ax1.grid(axis="y", color="#e0e0e0", linewidth=0.9, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)
ax1.set_ylim(0, counts.max() * 1.15)
ax1.set_xlim(-0.5, 1.5)
ax1.set_xticks(x_pos)
ax1.set_xticklabels(tick_lbl_1)
ax1.tick_params(axis="both", labelsize=12)

fig1.savefig("연령등급_분포.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: 연령등급_분포.png")
plt.close(fig1)

# ══════════════════════════════════════════════════════════════
#  그래프 2: 연령 등급별 리뷰 수 박스플롯
# ══════════════════════════════════════════════════════════════
groups     = [df.loc[df["age_rating"] == a, "log_review"].values for a in age_order]
tick_lbl_2 = [
    f"{age_labels.get(int(a), str(int(a)))}\nn={len(df[df['age_rating']==a]):,}"
    for a in age_order
]
box_colors = plt.cm.Oranges(np.linspace(0.3, 0.75, len(age_order)))

fig2, ax2 = plt.subplots(figsize=(10, 6), facecolor="white", layout="constrained")

bp = ax2.boxplot(
    groups,
    tick_labels=tick_lbl_2,
    patch_artist=True,
    medianprops=dict(color="#e74c3c", linewidth=2.5),
    whiskerprops=dict(color="#555555", linewidth=1.4),
    capprops=dict(color="#555555", linewidth=1.8),
    flierprops=dict(marker="o", markerfacecolor="#aaaaaa",
                    markersize=3.5, alpha=0.4, linestyle="none"),
    boxprops=dict(linewidth=1.4),
    widths=0.5,
    zorder=3,
)

for patch, color in zip(bp["boxes"], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.82)

for med_line, group in zip(bp["medians"], groups):
    median_val = np.median(group)
    x_pos      = med_line.get_xdata().mean()
    ax2.text(
        x_pos, median_val + 0.1,
        f"중앙값 {median_val:.2f}",
        ha="center", va="bottom",
        fontsize=11, fontweight="bold", color="#c0392b",
    )

ax2.set_title("연령 등급별 전체 리뷰 수 분포", fontsize=18, fontweight="bold", pad=16)
ax2.set_xlabel("연령 등급", fontsize=14, labelpad=10)
ax2.set_ylabel("log(전체 리뷰 수 + 1)", fontsize=14, labelpad=10)
ax2.set_facecolor("white")
ax2.grid(axis="y", color="#e0e0e0", linewidth=0.9, zorder=0)
ax2.spines[["top", "right"]].set_visible(False)
ax2.tick_params(axis="both", labelsize=12)

fig2.savefig("연령등급_리뷰수_관계.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: 연령등급_리뷰수_관계.png")
plt.close(fig2)
