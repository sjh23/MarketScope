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
df["log_dlc"]    = np.log1p(df["dlc_available"])
df["log_review"] = np.log1p(df["overall_review_count"])
df["has_dlc"]    = (df["dlc_available"] > 0).astype(int)

print(f"전체 샘플: {len(df):,}")
print(f"DLC 없음(0): {(df['has_dlc']==0).sum():,}  /  DLC 있음(1): {(df['has_dlc']==1).sum():,}")
print(f"dlc_available — max: {df['dlc_available'].max():.0f}, "
      f"mean: {df['dlc_available'].mean():.2f}, "
      f"median: {df['dlc_available'].median():.0f}")

# ══════════════════════════════════════════════════════════════
#  그래프 1: DLC 수 분포 — 로그 변환 전/후 히스토그램
# ══════════════════════════════════════════════════════════════
fig1, (ax_raw, ax_log) = plt.subplots(
    1, 2, figsize=(14, 6), facecolor="white", layout="constrained"
)

# 상위 1% 캡핑 (raw 시각화용)
cap99 = df["dlc_available"].quantile(0.99)
raw_data = df["dlc_available"].clip(upper=cap99)

# ── 왼쪽: 로그 변환 전 ──
ax_raw.hist(
    raw_data, bins=40,
    color="#4a90d9", edgecolor="white", linewidth=0.6, alpha=0.88,
)
ax_raw.set_title("DLC 수 분포 (변환 전)", fontsize=15, fontweight="bold", pad=14)
ax_raw.set_xlabel("DLC 수  (상위 1% 캡핑)", fontsize=12, labelpad=8)
ax_raw.set_ylabel("게임 수", fontsize=12, labelpad=8)
ax_raw.set_facecolor("white")
ax_raw.grid(axis="y", color="#e0e0e0", linewidth=0.8)
ax_raw.spines[["top", "right"]].set_visible(False)
ax_raw.tick_params(labelsize=10)

# 통계 주석
stats_raw = (f"평균: {df['dlc_available'].mean():.1f}\n"
             f"중앙값: {df['dlc_available'].median():.0f}\n"
             f"최댓값: {df['dlc_available'].max():.0f}")
ax_raw.text(0.97, 0.97, stats_raw, transform=ax_raw.transAxes,
            ha="right", va="top", fontsize=10, color="#444444",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5f5f5",
                      edgecolor="#cccccc", alpha=0.9))

# ── 오른쪽: 로그 변환 후 ──
ax_log.hist(
    df["log_dlc"], bins=40,
    color="#e67e22", edgecolor="white", linewidth=0.6, alpha=0.88,
)
ax_log.set_title("DLC 수 분포 (log1p 변환 후)", fontsize=15, fontweight="bold", pad=14)
ax_log.set_xlabel("log1p(DLC 수)", fontsize=12, labelpad=8)
ax_log.set_ylabel("게임 수", fontsize=12, labelpad=8)
ax_log.set_facecolor("white")
ax_log.grid(axis="y", color="#e0e0e0", linewidth=0.8)
ax_log.spines[["top", "right"]].set_visible(False)
ax_log.tick_params(labelsize=10)

stats_log = (f"평균: {df['log_dlc'].mean():.2f}\n"
             f"중앙값: {df['log_dlc'].median():.2f}\n"
             f"표준편차: {df['log_dlc'].std():.2f}")
ax_log.text(0.97, 0.97, stats_log, transform=ax_log.transAxes,
            ha="right", va="top", fontsize=10, color="#444444",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5f5f5",
                      edgecolor="#cccccc", alpha=0.9))

fig1.suptitle("Steam 게임 데이터 — DLC 수 분포", fontsize=17, fontweight="bold", color="#1a1a2e")

fig1.savefig("DLC수_분포_로그변환전후.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: DLC수_분포_로그변환전후.png")
plt.close(fig1)

# ══════════════════════════════════════════════════════════════
#  그래프 2: DLC 보유 여부별 전체 리뷰 수 박스플롯
# ══════════════════════════════════════════════════════════════
groups = [df.loc[df["has_dlc"] == 0, "log_review"].values,
          df.loc[df["has_dlc"] == 1, "log_review"].values]
n0, n1 = len(groups[0]), len(groups[1])
tick_lbl = [f"DLC 없음\nn={n0:,}", f"DLC 있음\nn={n1:,}"]
box_colors = ["#aed6f1", "#f0b27a"]

fig2, ax = plt.subplots(figsize=(10, 6), facecolor="white", layout="constrained")

bp = ax.boxplot(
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

for patch, color in zip(bp["boxes"], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.85)

# 중앙값 라벨
for med_line, group in zip(bp["medians"], groups):
    median_val = np.median(group)
    x_pos = med_line.get_xdata().mean()
    ax.text(
        x_pos, median_val + 0.1,
        f"중앙값 {median_val:.2f}",
        ha="center", va="bottom",
        fontsize=11, fontweight="bold", color="#c0392b",
    )

ax.set_title("DLC 보유 여부별 전체 리뷰 수 분포", fontsize=18, fontweight="bold", pad=16)
ax.set_xlabel("DLC 보유 여부", fontsize=14, labelpad=10)
ax.set_ylabel("log(전체 리뷰 수 + 1)", fontsize=14, labelpad=10)
ax.set_facecolor("white")
ax.grid(axis="y", color="#e0e0e0", linewidth=0.9, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlim(0.4, 2.6)
ax.tick_params(axis="both", labelsize=12)

fig2.savefig("DLC수_리뷰수_관계.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: DLC수_리뷰수_관계.png")
plt.close(fig2)
