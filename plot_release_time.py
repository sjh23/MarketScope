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
df["release_date"]  = pd.to_datetime(df["release_date"], format="%d %b, %Y", errors="coerce")
df["release_year"]  = df["release_date"].dt.year
df["release_month"] = df["release_date"].dt.month
df = df.dropna(subset=["release_year", "release_month"])

# ══════════════════════════════════════════════════════════════
#  그래프 1: 연도별 게임 출시 수 추이 라인 차트
# ══════════════════════════════════════════════════════════════
year_counts = (df[df["release_year"] >= 2010]
               .groupby("release_year")
               .size()
               .reset_index(name="count"))
year_counts["release_year"] = year_counts["release_year"].astype(int)

fig1, ax1 = plt.subplots(figsize=(14, 6), facecolor="white", layout="constrained")

# 영역 채우기
ax1.fill_between(year_counts["release_year"], year_counts["count"],
                 alpha=0.12, color="#2980b9")

# 라인
ax1.plot(year_counts["release_year"], year_counts["count"],
         color="#2980b9", linewidth=2.5, marker="o",
         markersize=8, markerfacecolor="white",
         markeredgecolor="#2980b9", markeredgewidth=2.5,
         zorder=4)

# 포인트 라벨
for _, row in year_counts.iterrows():
    y_offset = year_counts["count"].max() * 0.028
    ax1.text(row["release_year"], row["count"] + y_offset,
             f'{int(row["count"]):,}',
             ha="center", va="bottom", fontsize=9.5,
             fontweight="bold", color="#1a5276")

# 2013→2014 급증 강조
ax1.axvline(x=2014, color="#e74c3c", linewidth=1.2,
            linestyle="--", alpha=0.6, zorder=3)
ax1.text(2014.15, year_counts["count"].max() * 0.97,
         "Steam 그린라이트\n활성화 (~2014)",
         fontsize=9, color="#c0392b", va="top",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef9e7",
                   edgecolor="#e74c3c", alpha=0.85))

ax1.set_title("연도별 Steam 인디 게임 출시 수 추이 (2010~2024)",
              fontsize=17, fontweight="bold", pad=16)
ax1.set_xlabel("출시 연도", fontsize=13, labelpad=10)
ax1.set_ylabel("게임 수", fontsize=13, labelpad=10)
ax1.set_facecolor("white")
ax1.grid(axis="y", color="#e8e8e8", linewidth=0.9, zorder=0)
ax1.grid(axis="x", color="#eeeeee", linewidth=0.6, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)
ax1.set_xlim(2009.3, 2024.7)
ax1.set_ylim(0, year_counts["count"].max() * 1.18)
ax1.set_xticks(year_counts["release_year"])
ax1.tick_params(axis="both", labelsize=11)
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

fig1.savefig("출시연도_추이.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: 출시연도_추이.png")
plt.close(fig1)

# ══════════════════════════════════════════════════════════════
#  그래프 2: 월별 게임 출시 수 막대그래프
# ══════════════════════════════════════════════════════════════
month_labels = ["1월", "2월", "3월", "4월", "5월", "6월",
                "7월", "8월", "9월", "10월", "11월", "12월"]
month_counts = (df.groupby("release_month").size()
                  .reindex(range(1, 13), fill_value=0))

# 가장 많은 달 강조 색상
peak_month = month_counts.idxmax()
bar_colors = ["#f0b27a" if m == peak_month else "#85c1e9"
              for m in range(1, 13)]

fig2, ax2 = plt.subplots(figsize=(13, 6), facecolor="white", layout="constrained")

bars = ax2.bar(
    range(1, 13), month_counts.values,
    color=bar_colors, edgecolor="white", linewidth=1.2,
    width=0.5, zorder=3,
)

# 막대 위 게임 수
for bar, cnt in zip(bars, month_counts.values):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + month_counts.max() * 0.012,
        f"{cnt:,}",
        ha="center", va="bottom",
        fontsize=10, fontweight="bold", color="#333333",
    )

# 피크 달 강조 라벨
ax2.text(peak_month, month_counts[peak_month] + month_counts.max() * 0.08,
         f"최다 출시월\n{month_labels[peak_month-1]}",
         ha="center", va="bottom", fontsize=10, color="#c0392b",
         fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef9e7",
                   edgecolor="#e74c3c", alpha=0.9))

ax2.set_title("월별 Steam 인디 게임 출시 수 분포",
              fontsize=17, fontweight="bold", pad=16)
ax2.set_xlabel("출시 월", fontsize=13, labelpad=10)
ax2.set_ylabel("게임 수", fontsize=13, labelpad=10)
ax2.set_facecolor("white")
ax2.grid(axis="y", color="#e8e8e8", linewidth=0.9, zorder=0)
ax2.spines[["top", "right"]].set_visible(False)
ax2.set_xlim(0.3, 12.7)
ax2.set_ylim(0, month_counts.max() * 1.22)
ax2.set_xticks(range(1, 13))
ax2.set_xticklabels(month_labels)
ax2.tick_params(axis="both", labelsize=12)
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

fig2.savefig("출시월_분포.png", dpi=150, bbox_inches="tight",
             facecolor="white", edgecolor="none")
print("저장 완료: 출시월_분포.png")
plt.close(fig2)
