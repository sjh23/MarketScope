import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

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
else:
    print("경고: 한글 폰트를 찾지 못했습니다.")
plt.rcParams["axes.unicode_minus"] = False

# ── 데이터 로드 ────────────────────────────────────────────────
df = pd.read_csv("steam_final_analysis_paid_only.csv", low_memory=False)
df = df.dropna(subset=["dlc_available", "overall_review_count"])
df["has_dlc"]    = (df["dlc_available"] > 0).astype(int)
df["log_review"] = np.log1p(df["overall_review_count"])

total   = len(df)
n_no    = (df["has_dlc"] == 0).sum()
n_yes   = (df["has_dlc"] == 1).sum()
pct_no  = n_no  / total * 100
pct_yes = n_yes / total * 100
print(f"전체: {total:,}  /  DLC 없음: {n_no:,} ({pct_no:.1f}%)  /  DLC 있음: {n_yes:,} ({pct_yes:.1f}%)")

x_labels = ["DLC 없음(0)", "DLC 있음(1)"]
counts   = [n_no, n_yes]
pcts     = [pct_no, pct_yes]

# ══════════════════════════════════════════════════════════════
#  그래프 1: DLC 보유 여부 분포 막대그래프
# ══════════════════════════════════════════════════════════════
bar_colors = ["#5dade2", "#e59866"]

fig1, ax1 = plt.subplots(figsize=(10, 6), facecolor="white", layout="constrained")

x_pos = [0, 1]
bars = ax1.bar(
    x_pos, counts,
    color=bar_colors, edgecolor="white", linewidth=1.5,
    width=0.35, zorder=3,
)

# 막대 위 게임 수 + 비율 표시
for bar, cnt, pct in zip(bars, counts, pcts):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(counts) * 0.015,
        f"{cnt:,}개\n({pct:.1f}%)",
        ha="center", va="bottom",
        fontsize=12, fontweight="bold", color="#333333",
        linespacing=1.5,
    )

ax1.set_title("DLC 보유 여부 분포", fontsize=18, fontweight="bold", pad=16)
ax1.set_xlabel("DLC 보유 여부", fontsize=14, labelpad=10)
ax1.set_ylabel("게임 수", fontsize=14, labelpad=10)
ax1.set_facecolor("white")
ax1.grid(axis="y", color="#e0e0e0", linewidth=0.9, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)
ax1.set_ylim(0, max(counts) * 1.20)
ax1.set_xlim(-0.5, 1.5)
ax1.set_xticks(x_pos)
ax1.set_xticklabels(x_labels)
ax1.tick_params(axis="both", labelsize=12)

fig1.savefig("DLC_보유여부_분포.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: DLC_보유여부_분포.png")
plt.close(fig1)

# ══════════════════════════════════════════════════════════════
#  그래프 2: DLC 보유 여부별 리뷰 수 박스플롯
# ══════════════════════════════════════════════════════════════
groups = [df.loc[df["has_dlc"] == 0, "log_review"].values,
          df.loc[df["has_dlc"] == 1, "log_review"].values]
tick_lbl = [f"DLC 없음(0)\nn={n_no:,}", f"DLC 있음(1)\nn={n_yes:,}"]

fig2, ax2 = plt.subplots(figsize=(10, 6), facecolor="white", layout="constrained")

bp = ax2.boxplot(
    groups,
    tick_labels=tick_lbl,
    patch_artist=True,
    medianprops=dict(color="#e74c3c", linewidth=2.5),
    whiskerprops=dict(color="#555555", linewidth=1.4),
    capprops=dict(color="#555555", linewidth=1.8),
    flierprops=dict(marker="o", markerfacecolor="#aaaaaa",
                    markersize=3.5, alpha=0.4, linestyle="none"),
    boxprops=dict(linewidth=1.4),
    widths=0.45,
    zorder=3,
)

for patch, color in zip(bp["boxes"], bar_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.82)

# 중앙값 라벨
for med_line, group in zip(bp["medians"], groups):
    median_val = np.median(group)
    x_pos_m    = med_line.get_xdata().mean()
    ax2.text(
        x_pos_m, median_val + 0.1,
        f"중앙값 {median_val:.2f}",
        ha="center", va="bottom",
        fontsize=11, fontweight="bold", color="#c0392b",
    )

ax2.set_title("DLC 보유 여부별 전체 리뷰 수 분포", fontsize=18, fontweight="bold", pad=16)
ax2.set_xlabel("DLC 보유 여부", fontsize=14, labelpad=10)
ax2.set_ylabel("log(전체 리뷰 수 + 1)", fontsize=14, labelpad=10)
ax2.set_facecolor("white")
ax2.grid(axis="y", color="#e0e0e0", linewidth=0.9, zorder=0)
ax2.spines[["top", "right"]].set_visible(False)
ax2.set_xlim(0.4, 2.6)
ax2.tick_params(axis="both", labelsize=12)

fig2.savefig("DLC_보유여부_리뷰수_관계.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: DLC_보유여부_리뷰수_관계.png")
plt.close(fig2)
