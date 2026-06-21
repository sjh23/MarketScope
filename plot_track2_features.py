import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches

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

df    = pd.read_csv("steam_final_analysis_paid_only.csv", low_memory=False)
total = len(df)

# ── 공통: 화살표+설명 그리기 함수 ─────────────────────────────
def draw_arrow(ax, text):
    ax.set_facecolor("white")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.annotate("", xy=(0.85, 0.5), xytext=(0.15, 0.5),
                arrowprops=dict(arrowstyle="-|>", lw=2.5,
                                color="#555555", mutation_scale=22))
    ax.text(0.5, 0.5, text, ha="center", va="center",
            fontsize=9.5, color="#2c3e50", fontweight="bold",
            linespacing=1.6,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#eaf2ff",
                      edgecolor="#5dade2", linewidth=1.3, alpha=0.95),
            transform=ax.transAxes)

def fmt_ax(ax, title, xlabel, ylabel, color):
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10.5, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=10.5, labelpad=6)
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10)
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

def stat_box(ax, text, fc="#f8f9fa", ec="#aaaaaa"):
    ax.text(0.97, 0.97, text, transform=ax.transAxes,
            ha="right", va="top", fontsize=10, color="#333333",
            bbox=dict(boxstyle="round,pad=0.45", facecolor=fc,
                      edgecolor=ec, linewidth=1.2, alpha=0.95))

# ══════════════════════════════════════════════════════════════
#  그래프 1: 최근 리뷰 수 전처리 2단계
# ══════════════════════════════════════════════════════════════
null_cnt   = df["recent_review_count"].isna().sum()
null_pct   = null_cnt / total * 100
filled     = df["recent_review_count"].fillna(0)
log_filled = np.log1p(filled)
cap99      = df["recent_review_count"].quantile(0.99)

fig1, axes = plt.subplots(
    1, 3, figsize=(15, 5.5), facecolor="white", layout="constrained",
    gridspec_kw={"width_ratios": [4, 1.2, 4]}
)
fig1.suptitle("최근 리뷰 수 — 전처리 과정",
              fontsize=16, fontweight="bold", color="#1a1a2e")

# 1단계: 결측치 0 대체 후 (로그 변환 전)
ax = axes[0]
ax.hist(filled.clip(upper=cap99), bins=40, color="#e74c3c",
        edgecolor="white", linewidth=0.5, alpha=0.85)
fmt_ax(ax, "① 로그 변환 전  (결측치 → 0 대체)",
       f"최근 리뷰 수  (상위 1% 캡핑: {cap99:,.0f})", "게임 수", "#e74c3c")
zero_cnt = (filled == 0).sum()
stat_box(ax,
         f"전체: {total:,}개\n"
         f"결측치 {null_cnt:,}개 ({null_pct:.1f}%) → 0으로 대체\n"
         f"값 있음: {total-null_cnt:,}개 ({100-null_pct:.1f}%)",
         fc="#fff5f5", ec="#e74c3c")
ax.text(0.55, 0.65,
        "극단적 우측 편향\n(값 있는 게임도\n소수만 리뷰 多)",
        transform=ax.transAxes, ha="center", va="center",
        fontsize=10, color="#922b21",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fadbd8",
                  edgecolor="#e74c3c", alpha=0.85))

# 화살표
draw_arrow(axes[1], "log1p\n변환")

# 2단계: log1p 변환 후
ax = axes[2]
ax.hist(log_filled, bins=40, color="#27ae60",
        edgecolor="white", linewidth=0.5, alpha=0.85)
fmt_ax(ax, "② log1p 변환 후 최종",
       "log1p(최근 리뷰 수)", "게임 수", "#27ae60")
stat_box(ax,
         f"평균: {log_filled.mean():.3f}\n"
         f"중앙값: {log_filled.median():.3f}\n"
         f"최댓값: {log_filled.max():.3f}",
         fc="#f0fff4", ec="#27ae60")

fig1.savefig("최근리뷰수_분포및처리.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: 최근리뷰수_분포및처리.png")
plt.close(fig1)

# ══════════════════════════════════════════════════════════════
#  그래프 2: 최근 긍정 비율 전처리 2단계
# ══════════════════════════════════════════════════════════════
null_cnt2 = df["recent_review_%"].isna().sum()
null_pct2 = null_cnt2 / total * 100
filled2   = df["recent_review_%"].fillna(df["overall_review_%"])
raw2      = df["recent_review_%"].dropna()

fig2, axes2 = plt.subplots(
    1, 3, figsize=(15, 5.5), facecolor="white", layout="constrained",
    gridspec_kw={"width_ratios": [4, 1.2, 4]}
)
fig2.suptitle("최근 긍정 비율 — 전처리 과정",
              fontsize=16, fontweight="bold", color="#1a1a2e")

# 1단계: 원본 (결측치 포함 — 비결측만 표시, 빨간색)
ax = axes2[0]
ax.hist(raw2, bins=40, color="#e74c3c",
        edgecolor="white", linewidth=0.5, alpha=0.85)
fmt_ax(ax, "① 원본 데이터 (결측치 포함)",
       "최근 긍정 비율 (%)", "게임 수", "#e74c3c")
ax.set_xlim(0, 100)
stat_box(ax,
         f"전체: {total:,}개\n"
         f"값 있음: {total-null_cnt2:,}개 ({100-null_pct2:.1f}%)\n"
         f"결측(NaN): {null_cnt2:,}개 ({null_pct2:.1f}%)",
         fc="#fff5f5", ec="#e74c3c")

# 화살표 (박스 없이)
ax_arr = axes2[1]
ax_arr.set_facecolor("white")
ax_arr.set_xlim(0, 1); ax_arr.set_ylim(0, 1)
ax_arr.axis("off")
ax_arr.annotate("", xy=(0.85, 0.5), xytext=(0.15, 0.5),
                arrowprops=dict(arrowstyle="-|>", lw=2.5,
                                color="#555555", mutation_scale=22))
ax_arr.text(0.5, 0.63,
            "결측치 →\n전체 긍정\n비율로 대체",
            ha="center", va="bottom",
            fontsize=9.5, color="#2c3e50", fontweight="bold",
            linespacing=1.6,
            transform=ax_arr.transAxes)

# 2단계: 대체 후 (초록색)
ax = axes2[2]
ax.hist(filled2, bins=40, color="#27ae60",
        edgecolor="white", linewidth=0.5, alpha=0.85)
fmt_ax(ax, "② 결측치 → overall_review_% 대체 후",
       "최근 긍정 비율 (%)", "게임 수", "#27ae60")
ax.set_xlim(0, 100)
stat_box(ax,
         f"평균: {filled2.mean():.1f}%\n"
         f"중앙값: {filled2.median():.0f}%\n"
         f"결측치 0개",
         fc="#f0fff4", ec="#27ae60")

fig2.savefig("최근긍정비율_분포및처리.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: 최근긍정비율_분포및처리.png")
plt.close(fig2)

# ══════════════════════════════════════════════════════════════
#  그래프 3: 최근 리뷰 존재 여부 전처리 2단계
# ══════════════════════════════════════════════════════════════
has_review = df["recent_review_count"].notna().astype(int)
n_has  = has_review.sum()
n_nhas = (has_review == 0).sum()

bar_colors_b = ["#aaaaaa", "#e67e22"]
bar_colors_a = ["#85c1e9", "#e67e22"]

fig3, axes3 = plt.subplots(
    1, 3, figsize=(15, 6), facecolor="white", layout="constrained",
    gridspec_kw={"width_ratios": [4, 1.2, 4]}
)
fig3.suptitle("최근 리뷰 존재 여부 — 전처리 과정",
              fontsize=16, fontweight="bold", color="#1a1a2e")

# 1단계: 결측/비결측 원본
ax = axes3[0]
labels_b = ["값 있음\n(최근 리뷰 있음)", "결측(NaN)\n(최근 리뷰 없음)"]
vals_b   = [n_has, n_nhas]
pcts_b   = [n_has/total*100, n_nhas/total*100]
bars_b   = ax.bar([0, 1], vals_b, color=bar_colors_b,
                  edgecolor="white", linewidth=1.5, width=0.45, zorder=3)
for bar, cnt, pct in zip(bars_b, vals_b, pcts_b):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + max(vals_b)*0.015,
            f"{cnt:,}개\n({pct:.1f}%)",
            ha="center", va="bottom",
            fontsize=11, fontweight="bold", color="#333333",
            linespacing=1.4)
fmt_ax(ax, "① 원본 recent_review_count\n결측치 분포 확인",
       "값 유무", "게임 수", "gray")
ax.set_xlim(-0.5, 1.5); ax.set_ylim(0, max(vals_b)*1.22)
ax.set_xticks([0, 1]); ax.set_xticklabels(labels_b, fontsize=10.5)

# 화살표
draw_arrow(axes3[1], "결측치\n→ 0\n이진화\n(0 / 1)")

# 2단계: 이진 피처 결과
ax = axes3[2]
labels_a = ["리뷰 없음(0)\n(NaN → 0)", "리뷰 있음(1)\n(값 있음)"]
vals_a   = [n_nhas, n_has]
pcts_a   = [n_nhas/total*100, n_has/total*100]
bars_a   = ax.bar([0, 1], vals_a, color=bar_colors_a,
                  edgecolor="white", linewidth=1.5, width=0.45, zorder=3)
for bar, cnt, pct in zip(bars_a, vals_a, pcts_a):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + max(vals_a)*0.015,
            f"{cnt:,}개\n({pct:.1f}%)",
            ha="center", va="bottom",
            fontsize=11, fontweight="bold", color="#333333",
            linespacing=1.4)
fmt_ax(ax, "② has_recent_reviews 이진화 결과",
       "이진 값 (0 = 없음 / 1 = 있음)", "게임 수", "#e67e22")
ax.set_xlim(-0.5, 1.5); ax.set_ylim(0, max(vals_a)*1.22)
ax.set_xticks([0, 1]); ax.set_xticklabels(labels_a, fontsize=10.5)

# 중요도 강조 박스
ax.text(0.5, 0.60,
        "트랙 2 피처 중요도 1위\n(48.01%)",
        transform=ax.transAxes, ha="center", va="center",
        fontsize=11, color="#784212", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fef5e7",
                  edgecolor="#e67e22", linewidth=1.5, alpha=0.92))

fig3.savefig("최근리뷰_존재여부_분포및처리.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: 최근리뷰_존재여부_분포및처리.png")
plt.close(fig3)
