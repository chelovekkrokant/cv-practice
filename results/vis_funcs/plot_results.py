"""
Визуализация результатов из results/summary.csv.
Сравнивает все функции детектирования по метрикам и цветам.
Верхний ряд — yellow, нижний ряд — white.
Сохраняет график в results/comparison.png.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

CSV_PATH = "results/summary.csv"
OUT_PATH = "results/comparison.png"

METRICS = [
    ("wb_avg",     "WB"),
    ("roi_avg",    "ROI"),
    ("hsv_avg",    "HSV"),
    ("mask_avg",   "Mask"),
    ("detect_avg", "Detect"),
    ("total_avg",  "Total"),
]
VALID_PCT = ("valid_pct", "Valid %")

METHOD_ORDER = [
    "detect_line_fast",
    "detect_line_fast_hsv_only",
    "detect_line_fast_updated",
    "detect_line_fast_updated_hsv_only",
    "detect_line_fast_updated_polyfit",
    "detect_line_fast_updated_linregress",
    "detect_line_fast_updated_lstsq",
    "detect_line_fast_updated_huber",        # +
    "detect_line_accurate",  # +
    "detect_line_accurate_hsv_only",

]
METHOD_LABELS = {
    "detect_line_fast":                    "dlf",
    "detect_line_fast_updated":            "dlf_upd",
    "detect_line_fast_updated_polyfit":    "polyfit",
    "detect_line_fast_updated_linregress": "linreg",
    "detect_line_fast_updated_lstsq":      "lstsq",
    "detect_line_fast_updated_huber":      "huber",  # +
}
METHOD_HATCH = {
    "detect_line_fast":                    "",
    "detect_line_fast_updated":            "//",
    "detect_line_fast_updated_polyfit":    "\\",
    "detect_line_fast_updated_linregress": "xx",
    "detect_line_fast_updated_lstsq":      "oo",
    "detect_line_fast_updated_huber":      "**",     # +
}

COLOR_STYLE = {
    "yellow": "#E6B800",
    "white":  "#A0A0A0",
}
ROW_COLORS = ["yellow", "white"]

BASELINE = "detect_line_fast"


def _draw_row(axes, agg, methods, clr, bar_w, x_positions, y_top, all_panels):
    bar_color = COLOR_STYLE[clr]

    for ax, (metric, label) in zip(axes, all_panels):
        is_pct = metric == "valid_pct"

        for mi, method in enumerate(methods):
            row = agg[(agg["method"] == method) & (agg["color"] == clr)]
            if row.empty:
                continue
            val = float(row[metric].iloc[0])
            x = x_positions[mi]

            ax.bar(x, val,
                   width=bar_w,
                   color=bar_color,
                   hatch=METHOD_HATCH.get(method, ""),
                   alpha=0.9,
                   edgecolor="black",
                   linewidth=0.8)
            fmt = f"{val:.1f}" if is_pct else f"{val:.3f}"
            ax.text(x + bar_w / 2, val * 1.02,
                    fmt, ha="center", va="bottom",
                    fontsize=6.5, rotation=45)

            # Дельта vs baseline (только для таймингов)
            if not is_pct and method != BASELINE and BASELINE in methods:
                r_base = agg[(agg["method"] == BASELINE) & (agg["color"] == clr)]
                if not r_base.empty:
                    v_base = float(r_base[metric].iloc[0])
                    if v_base != 0:
                        delta = (val - v_base) / v_base * 100
                        sign = "+" if delta >= 0 else ""
                        ann_color = "green" if delta < 0 else "red"
                        ax.text(x + bar_w / 2, -0.07,
                                f"{sign}{delta:.0f}%",
                                ha="center", va="top", fontsize=6,
                                color=ann_color, fontweight="bold",
                                transform=ax.get_xaxis_transform(), clip_on=False)

        ax.set_xticks([x_positions[mi] + bar_w / 2 for mi in range(len(methods))])
        ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods],
                           fontsize=8, rotation=15, ha="right")
        ax.set_title(label, fontsize=11)
        if is_pct:
            ax.set_ylabel("%")
            ax.set_ylim(0, 115)
        else:
            ax.set_ylabel("мс")
            ax.set_ylim(0, y_top)
        ax.grid(axis="y", linestyle="--", alpha=0.4)


def main():
    df = pd.read_csv(CSV_PATH)

    agg_cols = [m for m, _ in METRICS] + ["valid_pct"]
    agg = (df.groupby(["method", "color"])
             [agg_cols]
             .mean()
             .reset_index())

    methods = [m for m in METHOD_ORDER if m in agg["method"].unique()]

    bar_w = 0.5
    gap   = 0.2
    x_positions = [mi * (bar_w + gap) for mi in range(len(methods))]

    global_max = agg[[m for m, _ in METRICS]].max().max()
    y_top = global_max * 1.4

    all_panels = METRICS + [VALID_PCT]
    n_panels = len(all_panels)

    fig, axes = plt.subplots(2, n_panels, figsize=(26, 10))

    # Синхронизируем Y только для колонок с таймингами (не valid_pct)
    n_timing = len(METRICS)
    for ri in range(2):
        for ci in range(1, n_timing):
            axes[ri][ci].sharey(axes[ri][0])
    fig.suptitle("Сравнение функций детектирования — тайминги (мс)", fontsize=13)

    for ri, clr in enumerate(ROW_COLORS):
        row_axes = axes[ri]
        row_axes[0].set_ylabel(f"{clr}\nмс", fontsize=10)
        _draw_row(row_axes, agg, methods, clr, bar_w, x_positions, y_top, all_panels)

    # Легенда: hatches = методы
    legend_handles = [
        mpatches.Patch(facecolor="#888",
                       hatch=METHOD_HATCH.get(m, ""),
                       edgecolor="black",
                       label=METHOD_LABELS.get(m, m),
                       alpha=0.9)
        for m in methods
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=len(legend_handles), fontsize=8,
               bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"График сохранён: {OUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()