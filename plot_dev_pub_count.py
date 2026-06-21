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

# ── 데이터 로드 & 파생 피처 생성 ────────────────────────────────
df = pd.read_csv("steam_final_analysis_paid_only.csv", low_memory=False)
dev_cnt = df["developer"].value_counts()
pub_cnt = df["publisher"].value_counts()
df["dev_game_count"] = df["developer"].map(dev_cnt).fillna(1)
df["pub_game_count"] = df["publisher"].map(pub_cnt).fillna(1)
df["log_dev_game_count"] = np.log1p(df["dev_game_count"])
df["log_pub_game_count"] = np.log1p(df["pub_game_count"])

print(f"개발사 게임 수 — max: {df['dev_game_count'].max():.0f}, "
      f"mean: {df['dev_game_count'].mean():.2f}, median: {df['dev_game_count'].median():.0f}")
print(f"퍼블리셔 게임 수 — max: {df['pub_game_count'].max():.0f}, "
      f"mean: {df['pub_game_count'].mean():.2f}, median: {df['pub_game_count'].median():.0f}")

# ── 공통 히스토그램 함수 ───────────────────────────────────────
def draw_hist_pair(raw_series, log_series, raw_xlabel, log_xlabel,
                   raw_color, log_color, title, filename):
    cap99 = raw_series.quantile(0.99)
    raw_data = raw_series.clip(upper=cap99)

    fig, (ax_r, ax_l) = plt.subplots(
        1, 2, figsize=(14, 6), facecolor="white", layout="constrained"
    )
    fig.suptitle(title, fontsize=17, fontweight="bold", color="#1a1a2e")

    # 공통 통계 박스 생성 함수
    def stat_box(ax, series, raw=True):
        if raw:
            txt = (f"평균: {series.mean():.1f}\n"
                   f"중앙값: {series.median():.0f}\n"
                   f"최댓값: {series.max():.0f}\n"
                   f"(상위 1% 캡핑: {cap99:.0f})")
        else:
            txt = (f"평균: {series.mean():.3f}\n"
                   f"중앙값: {series.median():.3f}\n"
                   f"최댓값: {series.max():.3f}")
        ax.text(0.97, 0.97, txt, transform=ax.transAxes,
                ha="right", va="top", fontsize=10.5, color="#333333",
                bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8f9fa",
                          edgecolor="#cccccc", alpha=0.95))

    # 왼쪽: 변환 전
    ax_r.hist(raw_data, bins=40, color=raw_color,
              edgecolor="white", linewidth=0.6, alpha=0.88)
    ax_r.set_title(f"{raw_xlabel} 분포 (변환 전)",
                   fontsize=14, fontweight="bold", pad=12)
    ax_r.set_xlabel(f"{raw_xlabel}  (상위 1% 캡핑)", fontsize=12, labelpad=8)
    ax_r.set_ylabel("게임 수", fontsize=12, labelpad=8)
    ax_r.set_facecolor("white")
    ax_r.grid(axis="y", color="#e0e0e0", linewidth=0.8)
    ax_r.spines[["top", "right"]].set_visible(False)
    ax_r.tick_params(labelsize=11)
    ax_r.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    stat_box(ax_r, raw_series, raw=True)

    # 오른쪽: log1p 변환 후
    ax_l.hist(log_series, bins=40, color=log_color,
              edgecolor="white", linewidth=0.6, alpha=0.88)
    ax_l.set_title(f"log1p({raw_xlabel}) 분포 (변환 후)",
                   fontsize=14, fontweight="bold", pad=12)
    ax_l.set_xlabel(f"log1p({raw_xlabel})", fontsize=12, labelpad=8)
    ax_l.set_ylabel("게임 수", fontsize=12, labelpad=8)
    ax_l.set_facecolor("white")
    ax_l.grid(axis="y", color="#e0e0e0", linewidth=0.8)
    ax_l.spines[["top", "right"]].set_visible(False)
    ax_l.tick_params(labelsize=11)
    ax_l.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    stat_box(ax_l, log_series, raw=False)

    fig.savefig(filename, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    print(f"저장 완료: {filename}")
    plt.close(fig)

# ══════════════════════════════════════════════════════════════
#  그래프 1: 개발사 게임 수 분포
# ══════════════════════════════════════════════════════════════
draw_hist_pair(
    raw_series  = df["dev_game_count"],
    log_series  = df["log_dev_game_count"],
    raw_xlabel  = "개발사 게임 수",
    log_xlabel  = "개발사 게임 수",
    raw_color   = "#5dade2",
    log_color   = "#2e86c1",
    title       = "개발사 카탈로그 규모 분포 (dev_game_count)",
    filename    = "개발사게임수_분포.png",
)

# ══════════════════════════════════════════════════════════════
#  그래프 2: 퍼블리셔 게임 수 분포
# ══════════════════════════════════════════════════════════════
draw_hist_pair(
    raw_series  = df["pub_game_count"],
    log_series  = df["log_pub_game_count"],
    raw_xlabel  = "퍼블리셔 게임 수",
    log_xlabel  = "퍼블리셔 게임 수",
    raw_color   = "#f0b27a",
    log_color   = "#ca6f1e",
    title       = "퍼블리셔 카탈로그 규모 분포 (pub_game_count)",
    filename    = "퍼블리셔게임수_분포.png",
)
