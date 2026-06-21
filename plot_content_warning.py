import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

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
total     = len(df)
null_cnt  = df["content_descriptor"].isna().sum()
val_cnt   = df["content_descriptor"].notna().sum()
null_pct  = null_cnt / total * 100
val_pct   = val_cnt  / total * 100

df["has_content_warning"] = df["content_descriptor"].notna().astype(int)
n_no  = (df["has_content_warning"] == 0).sum()
n_yes = (df["has_content_warning"] == 1).sum()
print(f"전체: {total:,}  /  경고 없음(0): {n_no:,} ({n_no/total*100:.1f}%)  /  경고 있음(1): {n_yes:,} ({n_yes/total*100:.1f}%)")

# ══════════════════════════════════════════════════════════════
#  그래프 1: 성인 콘텐츠 경고 여부 분포 막대그래프
# ══════════════════════════════════════════════════════════════
bar_colors = ["#85c1e9", "#e59866"]
x_labels   = ["경고 없음(0)", "경고 있음(1)"]
counts     = [n_no, n_yes]
pcts       = [n_no / total * 100, n_yes / total * 100]

fig1, ax1 = plt.subplots(figsize=(10, 6), facecolor="white", layout="constrained")

bars = ax1.bar(
    [0, 1], counts,
    color=bar_colors, edgecolor="white", linewidth=1.5,
    width=0.35, zorder=3,
)

for bar, cnt, pct in zip(bars, counts, pcts):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(counts) * 0.015,
        f"{cnt:,}개\n({pct:.1f}%)",
        ha="center", va="bottom",
        fontsize=12, fontweight="bold", color="#333333",
        linespacing=1.5,
    )

ax1.set_title("성인 콘텐츠 경고 여부 분포", fontsize=18, fontweight="bold", pad=16)
ax1.set_xlabel("성인 콘텐츠 경고 여부", fontsize=14, labelpad=10)
ax1.set_ylabel("게임 수", fontsize=14, labelpad=10)
ax1.set_facecolor("white")
ax1.grid(axis="y", color="#e0e0e0", linewidth=0.9, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)
ax1.set_ylim(0, max(counts) * 1.20)
ax1.set_xlim(-0.5, 1.5)
ax1.set_xticks([0, 1])
ax1.set_xticklabels(x_labels)
ax1.tick_params(axis="both", labelsize=12)

fig1.savefig("성인콘텐츠_분포.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: 성인콘텐츠_분포.png")
plt.close(fig1)

# ══════════════════════════════════════════════════════════════
#  그래프 2: 정제 전후 비교
# ══════════════════════════════════════════════════════════════
fig2, (ax_before, ax_mid, ax_after) = plt.subplots(
    1, 3, figsize=(15, 6), facecolor="white",
    gridspec_kw={"width_ratios": [5, 1.2, 5]},
    layout="constrained",
)

# ── 왼쪽: 정제 전 (원본 content_descriptor) ──
before_labels = ["비결측\n(경고 있음)", "결측\n(NaN)"]
before_vals   = [val_cnt, null_cnt]
before_colors = ["#e59866", "#cccccc"]

b_bars = ax_before.bar(
    [0, 1], before_vals,
    color=before_colors, edgecolor="white", linewidth=1.5,
    width=0.45, zorder=3,
)
for bar, cnt, pct in zip(b_bars, before_vals, [val_pct, null_pct]):
    ax_before.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(before_vals) * 0.015,
        f"{cnt:,}개\n({pct:.1f}%)",
        ha="center", va="bottom", fontsize=11, fontweight="bold", color="#333333",
        linespacing=1.5,
    )

# 결측치 강조 박스
ax_before.text(
    0.5, 0.55,
    f"결측치: {null_cnt:,}개\n({null_pct:.1f}%)",
    transform=ax_before.transAxes,
    ha="center", va="center", fontsize=11, color="#c0392b",
    fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#fef9e7",
              edgecolor="#e74c3c", linewidth=1.5, alpha=0.95),
)

ax_before.set_title("정제 전\n(content_descriptor 원본)", fontsize=13, fontweight="bold", pad=12)
ax_before.set_xlabel("값 유무", fontsize=12, labelpad=8)
ax_before.set_ylabel("게임 수", fontsize=12, labelpad=8)
ax_before.set_facecolor("white")
ax_before.grid(axis="y", color="#e0e0e0", linewidth=0.8, zorder=0)
ax_before.spines[["top", "right"]].set_visible(False)
ax_before.set_ylim(0, max(before_vals) * 1.25)
ax_before.set_xlim(-0.5, 1.5)
ax_before.set_xticks([0, 1])
ax_before.set_xticklabels(before_labels)
ax_before.tick_params(labelsize=11)

# ── 가운데: 변환 방법 설명 화살표 ──
ax_mid.set_facecolor("white")
ax_mid.set_xlim(0, 1)
ax_mid.set_ylim(0, 1)
ax_mid.axis("off")

ax_mid.annotate(
    "", xy=(0.88, 0.5), xytext=(0.12, 0.5),
    arrowprops=dict(arrowstyle="-|>", lw=2.5, color="#555555",
                    mutation_scale=22),
)
transform_txt = "변환 방법\n\nNaN\n→ 0\n\n값 있음\n→ 1"
ax_mid.text(0.5, 0.5, transform_txt,
            ha="center", va="center", fontsize=10.5, color="#2c3e50",
            fontweight="bold", linespacing=1.6,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#eaf2ff",
                      edgecolor="#5dade2", linewidth=1.5, alpha=0.95),
            transform=ax_mid.transAxes)

# ── 오른쪽: 정제 후 (has_content_warning) ──
after_labels  = ["경고 없음(0)", "경고 있음(1)"]
after_vals    = [n_no, n_yes]
after_colors  = ["#85c1e9", "#e59866"]

a_bars = ax_after.bar(
    [0, 1], after_vals,
    color=after_colors, edgecolor="white", linewidth=1.5,
    width=0.45, zorder=3,
)
for bar, cnt, pct in zip(a_bars, after_vals, [n_no/total*100, n_yes/total*100]):
    ax_after.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(after_vals) * 0.015,
        f"{cnt:,}개\n({pct:.1f}%)",
        ha="center", va="bottom", fontsize=11, fontweight="bold", color="#333333",
        linespacing=1.5,
    )

# 처리 결과 박스
ax_after.text(
    0.5, 0.55,
    f"결측치 0개\n(전부 0 또는 1로 대체)",
    transform=ax_after.transAxes,
    ha="center", va="center", fontsize=11, color="#1a7a4a",
    fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#eafaf1",
              edgecolor="#27ae60", linewidth=1.5, alpha=0.95),
)

ax_after.set_title("정제 후\n(has_content_warning 이진화)", fontsize=13, fontweight="bold", pad=12)
ax_after.set_xlabel("이진 값", fontsize=12, labelpad=8)
ax_after.set_ylabel("게임 수", fontsize=12, labelpad=8)
ax_after.set_facecolor("white")
ax_after.grid(axis="y", color="#e0e0e0", linewidth=0.8, zorder=0)
ax_after.spines[["top", "right"]].set_visible(False)
ax_after.set_ylim(0, max(after_vals) * 1.25)
ax_after.set_xlim(-0.5, 1.5)
ax_after.set_xticks([0, 1])
ax_after.set_xticklabels(after_labels)
ax_after.tick_params(labelsize=11)

fig2.suptitle("성인 콘텐츠 경고(has_content_warning) 피처 정제 과정",
              fontsize=16, fontweight="bold", color="#1a1a2e")

fig2.savefig("성인콘텐츠_정제과정.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: 성인콘텐츠_정제과정.png")
plt.close(fig2)
