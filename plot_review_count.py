import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker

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

# ── 데이터 로드 ────────────────────────────────────────────────
df = pd.read_csv("steam_final_analysis_paid_only.csv", low_memory=False)
df = df.dropna(subset=["overall_review_count"])
raw  = df["overall_review_count"]
log_ = np.log1p(raw)

cap99 = raw.quantile(0.99)
print(f"overall_review_count — max: {raw.max():,.0f}, mean: {raw.mean():,.1f}, "
      f"median: {raw.median():.0f}, 99pct: {cap99:,.0f}")

# ── 그래프 ─────────────────────────────────────────────────────
fig, (ax_r, ax_l) = plt.subplots(
    1, 2, figsize=(14, 6), facecolor="white", layout="constrained"
)
fig.suptitle("전체 리뷰 수 분포 — 로그 변환 전/후 비교",
             fontsize=17, fontweight="bold", color="#1a1a2e")

# ── 왼쪽: 변환 전 (빨간 계열) ──────────────────────────────────
ax_r.hist(raw.clip(upper=cap99), bins=50,
          color="#e74c3c", edgecolor="white", linewidth=0.5, alpha=0.85)

ax_r.set_title("변환 전 (Raw)", fontsize=15, fontweight="bold", pad=13)
ax_r.set_xlabel("전체 리뷰 수  (상위 1% 캡핑)", fontsize=12, labelpad=8)
ax_r.set_ylabel("게임 수", fontsize=12, labelpad=8)
ax_r.set_facecolor("white")
ax_r.grid(axis="y", color="#e8e8e8", linewidth=0.8)
ax_r.spines[["top", "right"]].set_visible(False)
ax_r.tick_params(labelsize=11)
ax_r.xaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax_r.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

stats_r = (f"평균:   {raw.mean():,.1f}\n"
           f"중앙값: {raw.median():.0f}\n"
           f"최댓값: {raw.max():,.0f}")
ax_r.text(0.97, 0.97, stats_r, transform=ax_r.transAxes,
          ha="right", va="top", fontsize=11, color="#333333",
          fontfamily=font_name,
          bbox=dict(boxstyle="round,pad=0.5", facecolor="#fff5f5",
                    edgecolor="#e74c3c", linewidth=1.2, alpha=0.95))

# 극단 편포 주석
ax_r.text(0.60, 0.72,
          "극단적 우측 편포\n(소수 게임이 수십만 리뷰)",
          transform=ax_r.transAxes,
          ha="center", va="center", fontsize=10, color="#922b21",
          bbox=dict(boxstyle="round,pad=0.4", facecolor="#fadbd8",
                    edgecolor="#e74c3c", alpha=0.85))

# ── 오른쪽: 변환 후 (초록 계열) ────────────────────────────────
ax_l.hist(log_, bins=50,
          color="#27ae60", edgecolor="white", linewidth=0.5, alpha=0.85)

ax_l.set_title("변환 후  (log1p)", fontsize=15, fontweight="bold", pad=13)
ax_l.set_xlabel("log1p(전체 리뷰 수)", fontsize=12, labelpad=8)
ax_l.set_ylabel("게임 수", fontsize=12, labelpad=8)
ax_l.set_facecolor("white")
ax_l.grid(axis="y", color="#e8e8e8", linewidth=0.8)
ax_l.spines[["top", "right"]].set_visible(False)
ax_l.tick_params(labelsize=11)
ax_l.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

stats_l = (f"평균:   {log_.mean():.3f}\n"
           f"중앙값: {log_.median():.3f}\n"
           f"최댓값: {log_.max():.3f}")
ax_l.text(0.97, 0.97, stats_l, transform=ax_l.transAxes,
          ha="right", va="top", fontsize=11, color="#333333",
          fontfamily=font_name,
          bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0fff4",
                    edgecolor="#27ae60", linewidth=1.2, alpha=0.95))

# 정규분포 근사 주석
ax_l.text(0.38, 0.82,
          "정규분포에 근사\n(모델 학습 적합)",
          transform=ax_l.transAxes,
          ha="center", va="center", fontsize=10, color="#1a6b37",
          bbox=dict(boxstyle="round,pad=0.4", facecolor="#d5f5e3",
                    edgecolor="#27ae60", alpha=0.85))

fig.savefig("전체리뷰수_분포_로그변환전후.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("저장 완료: 전체리뷰수_분포_로그변환전후.png")
plt.close(fig)
