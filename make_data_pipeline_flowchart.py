import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


def _set_korean_font():
    # Prefer Windows Korean fonts; fall back gracefully.
    preferred = [
        "Malgun Gothic",
        "AppleGothic",
        "NanumGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            mpl.rcParams["font.family"] = name
            mpl.rcParams["axes.unicode_minus"] = False
            return name
    mpl.rcParams["axes.unicode_minus"] = False
    return None


def add_box(ax, x, y, w, h, title, body, edge="#3B82F6", face="#111C33"):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=2.0,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(box)

    # right-side icon panel (keeps text spacious)
    panel_w = 0.18 * w
    panel = FancyBboxPatch(
        (x + w - panel_w, y),
        panel_w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=0.0,
        edgecolor=None,
        facecolor="#0D1730",
        alpha=0.95,
    )
    ax.add_patch(panel)
    ax.plot(
        [x + w - panel_w, x + w - panel_w],
        [y + 0.10 * h, y + 0.90 * h],
        color="#1D4ED8",
        linewidth=1.2,
        alpha=0.6,
    )

    ax.text(
        x + 0.06 * w,
        y + h - 0.20 * h,
        title,
        color="white",
        fontsize=14,
        fontweight="bold",
        va="center",
        ha="left",
    )
    ax.text(
        x + 0.06 * w,
        y + h - 0.36 * h,
        body,
        color="#B9D7FF",
        fontsize=11.2,
        va="top",
        ha="left",
        linespacing=1.35,
    )
    return {"x": x, "y": y, "w": w, "h": h, "panel_w": panel_w}


def add_arrow(ax, x1, y1, x2, y2, color="#60A5FA"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=18,
        linewidth=2.4,
        color=color,
        shrinkA=6,
        shrinkB=6,
    )
    ax.add_patch(arr)


def add_icon(ax, cx, cy, symbol):
    ax.text(
        cx,
        cy,
        symbol,
        fontsize=18,
        color="#E6F2FF",
        va="center",
        ha="center",
        fontweight="bold",
    )


def draw_icon(ax, box, kind: str):
    # Draw simple, font-independent pictograms inside the icon panel.
    x, y, w, h, panel_w = box["x"], box["y"], box["w"], box["h"], box["panel_w"]
    cx = x + w - panel_w / 2
    cy = y + 0.62 * h
    stroke = "#93C5FD"
    fill = "#111C33"
    lw = 2.0

    if kind == "raw":
        # database: 3 stacked rounded rectangles
        for i in range(3):
            r = FancyBboxPatch(
                (cx - 0.05, cy - 0.06 - i * 0.04),
                0.10,
                0.035,
                boxstyle="round,pad=0.004,rounding_size=0.01",
                linewidth=lw,
                edgecolor=stroke,
                facecolor=fill,
            )
            ax.add_patch(r)
    elif kind == "fe":
        # gear-like: circle + small teeth rectangles
        ax.add_patch(Circle((cx, cy - 0.03), radius=0.045, fill=False, edgecolor=stroke, linewidth=lw))
        ax.add_patch(Circle((cx, cy - 0.03), radius=0.018, fill=False, edgecolor=stroke, linewidth=lw))
        for dx, dy in [(0, 0.06), (0, -0.12), (0.06, -0.03), (-0.06, -0.03)]:
            ax.add_patch(
                Rectangle(
                    (cx + dx - 0.012, cy + dy - 0.012),
                    0.024,
                    0.024,
                    linewidth=lw,
                    edgecolor=stroke,
                    facecolor=fill,
                )
            )
    elif kind == "clean":
        # filter funnel
        funnel = Polygon(
            [
                (cx - 0.055, cy + 0.02),
                (cx + 0.055, cy + 0.02),
                (cx + 0.020, cy - 0.03),
                (cx + 0.010, cy - 0.06),
                (cx - 0.010, cy - 0.06),
                (cx - 0.020, cy - 0.03),
            ],
            closed=True,
            edgecolor=stroke,
            facecolor=fill,
            linewidth=lw,
        )
        ax.add_patch(funnel)
    elif kind == "opt":
        # sliders: three lines with knobs
        for j, yy in enumerate([cy + 0.02, cy - 0.03, cy - 0.08]):
            ax.plot([cx - 0.055, cx + 0.055], [yy, yy], color=stroke, linewidth=lw)
            knob_x = cx - 0.02 if j == 0 else (cx + 0.015 if j == 1 else cx - 0.005)
            ax.add_patch(Circle((knob_x, yy), radius=0.012, edgecolor=stroke, facecolor="#0B1220", linewidth=lw))
    elif kind == "out":
        # dashboard: frame + 3 bars
        frame = FancyBboxPatch(
            (cx - 0.058, cy - 0.095),
            0.116,
            0.10,
            boxstyle="round,pad=0.004,rounding_size=0.01",
            linewidth=lw,
            edgecolor=stroke,
            facecolor=fill,
        )
        ax.add_patch(frame)
        bars = [0.03, 0.06, 0.045]
        for i, bh in enumerate(bars):
            ax.add_patch(
                Rectangle(
                    (cx - 0.045 + i * 0.03, cy - 0.09),
                    0.02,
                    bh,
                    linewidth=0,
                    facecolor="#3B82F6",
                    alpha=0.9,
                )
            )


def main():
    _set_korean_font()
    # 16:9 canvas (light theme)
    bg = "#F8FAFC"
    fig = plt.figure(figsize=(16, 9), facecolor=bg)
    ax = fig.add_subplot(111)
    ax.set_facecolor(bg)
    # Provide a small safety margin so nothing gets clipped.
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")

    # subtle dotted grid (very light)
    xs_grid = [i / 40 for i in range(41)]
    ys_grid = [i / 24 for i in range(25)]
    for yy in ys_grid:
        ax.scatter(
            xs_grid,
            [yy] * len(xs_grid),
            s=1.1,
            color="#CBD5E1",
            alpha=0.25,
            linewidths=0,
        )

    ax.text(
        0.5,
        0.93,
        "SavePoint Data Pipeline",
        color="#0F172A",
        fontsize=26,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax.text(
        0.5,
        0.902,
        "End-to-end workflow: from SteamDB raw data to optimized model & dashboard",
        color="#2563EB",
        fontsize=12,
        ha="center",
        va="center",
    )

    # layout (2-row to avoid cramped boxes)
    w = 0.28
    h = 0.20
    gap_x = 0.06
    y_top = 0.62
    y_bottom = 0.36
    x0_top = 0.06
    xs_top = [x0_top + i * (w + gap_x) for i in range(3)]
    x0_bottom = 0.22
    xs_bottom = [x0_bottom + i * (w + gap_x) for i in range(2)]

    box_edge = "#2563EB"
    box_face = "#FFFFFF"

    b1 = add_box(
        ax,
        xs_top[0],
        y_top,
        w,
        h,
        "Raw Data",
        "SteamDB 기반\n5만 개 원본 데이터셋",
        edge=box_edge,
        face=box_face,
    )
    draw_icon(ax, b1, "raw")

    b2 = add_box(
        ax,
        xs_top[1],
        y_top,
        w,
        h,
        "Feature Engineering",
        "지훈 설계 3대 지표 산출\n- 현지화 밀도\n- 상업적 가치 지표\n- 시장 노출 지수",
        edge=box_edge,
        face=box_face,
    )
    draw_icon(ax, b2, "fe")

    b3 = add_box(
        ax,
        xs_top[2],
        y_top,
        w,
        h,
        "Data Cleaning",
        "잔차 분석 기반\n무료 게임 및 아웃라이어 제거\n(Paid Only)",
        edge=box_edge,
        face=box_face,
    )
    draw_icon(ax, b3, "clean")

    # red circled annotation
    circ = Circle(
        (xs_top[2] + 0.48 * w, y_top + 0.18 * h),
        radius=0.055,
        fill=False,
        edgecolor="red",
        linewidth=2.5,
        alpha=0.95,
    )
    ax.add_patch(circ)
    ax.text(
        xs_top[2] + 0.48 * w,
        y_top + 0.18 * h - 0.090,
        "Free-to-Play\nOutliers",
        color="#FF7B7B",
        fontsize=10,
        ha="center",
        va="top",
        fontweight="bold",
    )

    b4 = add_box(
        ax,
        xs_bottom[0],
        y_bottom,
        w,
        h,
        "Model Optimization",
        "Log1p 변환\n하이퍼파라미터 튜닝",
        edge=box_edge,
        face=box_face,
    )
    draw_icon(ax, b4, "opt")

    b5 = add_box(
        ax,
        xs_bottom[1],
        y_bottom,
        w,
        h,
        "Final Output",
        "R² 91% 달성\n리스크 관리 대시보드\n(Streamlit) 구현",
        edge=box_edge,
        face=box_face,
    )
    draw_icon(ax, b5, "out")

    # arrows (roomy, consistent)
    arrow_color = "#2563EB"
    add_arrow(ax, xs_top[0] + w, y_top + 0.5 * h, xs_top[1], y_top + 0.5 * h, color=arrow_color)
    add_arrow(ax, xs_top[1] + w, y_top + 0.5 * h, xs_top[2], y_top + 0.5 * h, color=arrow_color)
    # down arrow to next row
    add_arrow(ax, xs_top[2] + 0.5 * w, y_top, xs_bottom[0] + 0.5 * w, y_bottom + h, color=arrow_color)
    add_arrow(ax, xs_bottom[0] + w, y_bottom + 0.5 * h, xs_bottom[1], y_bottom + 0.5 * h, color=arrow_color)

    # bottom ribbon (process style)
    ribbon = FancyBboxPatch(
        (0.06, 0.10),
        0.94,
        0.18,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.2,
        edgecolor="#2563EB",
        facecolor="#EFF6FF",
        alpha=1.0,
    )
    ax.add_patch(ribbon)
    ax.text(
        0.08,
        0.225,
        "Key idea",
        color="#0F172A",
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax.text(
        0.08,
        0.185,
        "무료(F2P) 대작의 '리뷰는 큰데 매출은 0'인 바닥(outlier floor)을 제거하면,\n유료 게임군에서 리뷰 수 ↔ 매출의 선형성이 크게 개선되어 예측 안정성과 해석력이 상승합니다.",
        color="#334155",
        fontsize=11,
        ha="left",
        va="top",
        linespacing=1.35,
    )

    # Avoid overly aggressive "tight" cropping which can clip outer elements.
    fig.savefig(
        "data_pipeline_flowchart.png",
        dpi=220,
        facecolor=fig.get_facecolor(),
        pad_inches=0.35,
    )


if __name__ == "__main__":
    main()

