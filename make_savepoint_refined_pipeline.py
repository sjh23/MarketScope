import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import textwrap
import re


def _set_korean_font():
    preferred = [
        "Malgun Gothic",
        "AppleGothic",
        "NanumGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
        "DejaVu Sans",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            mpl.rcParams["font.family"] = name
            mpl.rcParams["axes.unicode_minus"] = False
            return name
    mpl.rcParams["axes.unicode_minus"] = False
    return None


def _wrap_text(s: str, max_chars: int) -> str:
    """
    Word-wrap for mixed Korean/English text.
    - If spaces exist, wrap by words.
    - Otherwise wrap by character count (useful for Korean).
    """
    s = " ".join(str(s).replace("\n", " ").split())
    if not s:
        return s
    max_chars = max(8, int(max_chars))
    has_hangul = re.search(r"[가-힣]", s) is not None
    # Korean often needs character-based wrapping even when spaces exist.
    if has_hangul:
        return "\n".join(
            textwrap.wrap(
                s,
                width=max_chars,
                break_long_words=True,
                break_on_hyphens=False,
            )
        )
    if " " in s:
        return "\n".join(
            textwrap.wrap(
                s,
                width=max_chars,
                break_long_words=True,
                break_on_hyphens=False,
            )
        )
    return "\n".join(
        textwrap.wrap(s, width=max_chars, break_long_words=True, break_on_hyphens=False)
    )


def add_stage(ax, x, y, w, h, title, body, edge, face, title_color, body_color):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.03",
        linewidth=2.2,
        edgecolor=edge,
        facecolor=face,
        zorder=5,
    )
    ax.add_patch(box)

    # generous internal padding
    pad_x = 0.08 * w
    pad_y = 0.12 * h
    inner_w = w - 2 * pad_x

    # heuristic: chars per line based on inner width
    title_chars = int(12 + inner_w * 60)
    body_chars = int(12 + inner_w * 62)
    title_wrapped = _wrap_text(title, title_chars)
    body_wrapped = _wrap_text(body, body_chars)

    ax.text(
        x + w / 2,
        y + h - pad_y,
        title_wrapped,
        fontsize=17,
        fontweight="heavy",
        color=title_color,
        ha="center",
        va="top",
        zorder=6,
    )
    ax.text(
        x + w / 2,
        y + h - pad_y - 0.34 * h,
        body_wrapped,
        fontsize=11.3,
        color=body_color,
        ha="center",
        va="top",
        linespacing=1.42,
        multialignment="center",
        zorder=6,
    )


def add_arrow(ax, x1, y1, x2, y2, color):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=18,
        linewidth=2.4,
        color=color,
        shrinkA=0,
        shrinkB=0,
        capstyle="round",
        joinstyle="round",
        zorder=2,
    )
    ax.add_patch(arr)


def main():
    _set_korean_font()

    bg = "#071326"  # dark navy
    edge = "#60A5FA"  # light blue
    face = "#0B1B38"
    title_color = "#F8FAFC"
    body_color = "#CFE7FF"
    arrow_color = "#93C5FD"

    # Wider canvas gives text more real pixel room
    fig = plt.figure(figsize=(22, 7), facecolor=bg)
    ax = fig.add_subplot(111)
    ax.set_facecolor(bg)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # subtle top title
    ax.text(
        0.5,
        0.90,
        "SavePoint Data Pipeline",
        fontsize=25,
        fontweight="bold",
        color=title_color,
        ha="center",
        va="center",
    )

    # layout: 5 boxes in a row, wide canvas
    y = 0.44
    h = 0.28
    # increase spacing while keeping generous side margins
    x0 = 0.06
    x1 = 0.94
    gap_mult = 1.75  # ~1.5x~2x wider feeling
    # solve width so 5 boxes + 4 gaps fit inside [x0, x1]
    # (gap = gap_mult * w)
    w = (x1 - x0) / (5 + 4 * gap_mult)
    gap = gap_mult * w
    xs = [x0 + i * (w + gap) for i in range(5)]

    stages = [
        ("[데이터 수집]", "SteamDB 기반 5만 개 Raw Data 확보"),
        ("[지표 설계]", "현지화 밀도 / 상업적 가치 / 시장 노출 지수 산출"),
        ("[데이터 정제]", "잔차 분석을 통한 무료(F2P) 대작 및 이상치 제거"),
        ("[모델 최적화]", "Log1p 변환 적용 및 XGBoost 하이퍼파라미터 튜닝"),
        ("[최종 출력]", "R² 91% 달성 및 리스크 관리 대시보드 구현"),
    ]

    # arrows first (so boxes sit on top)
    arrow_y = y + 0.52 * h
    # User request: remove long connecting lines.
    # Keep a single short right-arrow symbol between boxes.
    for i in range(4):
        mid_x = (xs[i] + w + xs[i + 1]) / 2
        ax.text(
            mid_x,
            arrow_y,
            "→",
            fontsize=26,
            color=arrow_color,
            ha="center",
            va="center",
            fontweight="bold",
            zorder=3,
        )

    # boxes on top
    for i, (title, body) in enumerate(stages):
        add_stage(
            ax,
            xs[i],
            y,
            w,
            h,
            title,
            body,
            edge=edge,
            face=face,
            title_color=title_color,
            body_color=body_color,
        )

    # footer
    ax.text(
        0.5,
        0.07,
        "SavePoint: Data-Driven Risk Management Workflow",
        fontsize=11,
        color="#A7C7FF",
        ha="center",
        va="center",
    )

    # Save both names to avoid confusion in the editor.
    for out_name in ["savepoint_final_pipeline.png", "savepoint_refined_pipeline.png"]:
        fig.savefig(
            out_name,
            dpi=220,
            facecolor=fig.get_facecolor(),
            pad_inches=0.35,
        )


if __name__ == "__main__":
    main()

