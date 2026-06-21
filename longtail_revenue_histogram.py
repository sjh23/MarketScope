"""
롱테일(Long-tail) 매출 분포 히스토그램 예시.
Matplotlib + Seaborn, 흰 배경·얇은 막대·희미한 격자.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Windows 한글 라벨용 (없으면 기본 폰트로 폴백)
plt.rcParams["font.family"] = ["Malgun Gothic", "Apple SD Gothic Neo", "NanumGothic", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

rng = np.random.default_rng(42)

# 대부분 0~1억(1e8) KRW 부근에 몰린 인디 규모 매출
n_small = 6_000
small = rng.lognormal(mean=np.log(2e6), sigma=1.15, size=n_small)
small = np.clip(small, 0, 1e8)

# 소수 중소 규모(1억 초과 ~ 수십억)
n_mid = 400
mid = 1e8 + rng.exponential(scale=3e7, size=n_mid)
mid = np.clip(mid, 1e8, 8e8)

revenues = np.concatenate([small, mid])

# 오른쪽 끝 AAA 대작 2개 (스케일상 멀리 떨어짐)
aaa = np.array([6.2e11, 9.8e11])  # 약 6200억, 9800억 수준(예시)
revenues = np.concatenate([revenues, aaa])

# 0~1억은 촘촘히, 이후는 로그적으로 넓어지는 bin 경계
bin_edges = np.unique(
    np.concatenate(
        [
            np.linspace(0, 1e8, 55),
            np.geomspace(1e8, 5e10, 18)[1:],
            np.linspace(5e10, 1.05e12, 12)[1:],
        ]
    )
)

sns.set_theme(style="white", context="notebook")
fig, ax = plt.subplots(figsize=(12, 5.5), facecolor="white")
ax.set_facecolor("white")

counts, edges, patches = ax.hist(
    revenues,
    bins=bin_edges,
    color="#4C72B0",
    edgecolor="white",
    linewidth=0.35,
    rwidth=0.68,
)

ax.set_xlabel("매출", fontsize=12)
ax.set_ylabel("게임 수", fontsize=12)
ax.tick_params(colors="#333333")
ax.grid(True, axis="both", alpha=0.12, linestyle="-", linewidth=0.6, color="#888888")
for spine in ax.spines.values():
    spine.set_linewidth(0.6)
    spine.set_color("#bbbbbb")

# AAA 막대(최대 매출이 속한 bin) 중심과 높이
i_aaa = int(np.searchsorted(edges, float(aaa.max()), side="right") - 1)
i_aaa = max(0, min(i_aaa, len(counts) - 1))
bar_center = 0.5 * (edges[i_aaa] + edges[i_aaa + 1])
bar_top = float(counts[i_aaa])

ax.annotate(
    "데이터 왜곡의 원인(AAA)",
    xy=(bar_center, bar_top),
    xytext=(bar_center * 0.55, bar_top + max(counts) * 0.35),
    textcoords="data",
    fontsize=11,
    color="crimson",
    ha="center",
    arrowprops=dict(
        arrowstyle="->",
        color="crimson",
        lw=1.6,
        shrinkA=2,
        shrinkB=4,
    ),
)

fig.tight_layout()
fig.savefig(
    "longtail_revenue.png",
    dpi=180,
    facecolor="white",
    bbox_inches="tight",
)
plt.show()
