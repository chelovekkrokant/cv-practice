"""
Визуализация результатов из results/evaluation_summary.csv.
Сравнивает методы детектирования по метрикам точности.
Верхний ряд — yellow, нижний ряд — white.
Сохраняет график в results/accuracy_comparison.png.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

CSV_PATH = "results/evaluation_summary.csv"
OUT_PATH = "results/accuracy_comparison.png"

# METRICS = [
#     ("delta_k_avg",       "Δk avg"),
#     ("delta_degrees_avg", "Δ° avg"),
#     ("delta_b_avg",       "Δb avg (% h)"),
#     ("x_error_50_avg",    "x_err@50% (% w)"),
#     ("x_error_60_avg",    "x_err@60% (% w)"),
#     ("x_error_70_avg",    "x_err@70% (% w)"),
#     ("x_error_80_avg",    "x_err@80% (% w)"),
# ]
METRICS = [
    ("delta_k_avg",       "Δk avg"),
    ("delta_degrees_avg", "Δ° avg"),
    ("delta_b_avg",       "Δb avg (% h)"),
    # ("x_error_50_avg",    "x_err@50% (% w)"),
    # ("x_error_60_avg",    "x_err@60% (% w)"),
    # ("x_error_70_avg",    "x_err@70% (% w)"),
    # ("x_error_80_avg",    "x_err@80% (% w)"),
]
METRICS_PCT = [
    ("fn_pct",    "FN %"),
    ("fp_pct",    "FP %"),
    ("inp_pct",   "INP %"),
    ("total_pct", "FN+FP+INP %"),
]

# Фиксированные максимумы осей (не зависят от данных)
FIXED_YTOP = {
    "delta_degrees_avg": 180,
    "delta_b_avg":        50,
    "x_error_50_avg":     50,
    "x_error_60_avg":     50,
    "x_error_70_avg":     50,
    "x_error_80_avg":     50,
    "fn_pct":             100,
    "fp_pct":             100,
    "inp_pct":            100,
    "total_pct":         100,
}

METHOD_ORDER = [
    "detect_line_fast",
    "detect_line_fast_hsv_only",
"detect_line_fast_full",
    "detect_line_fast_base",
    "detect_line_fast_updated",
    "detect_line_fast_updated_hsv_only",
    "detect_line_fast_updated_full",
    "detect_line_fast_updated_polyfit",
    "detect_line_fast_updated_linregress",
    "detect_line_fast_updated_lstsq",
    "detect_line_fast_updated_huber",
    "detect_line_accurate",
    "detect_line_accurate_hsv_only",
    "detect_line_accurate_full",
]
METHOD_LABELS = {
    "detect_line_fast":                    "dlf",
    "detect_line_fast_updated":            "dlf_upd",
    "detect_line_fast_updated_hsv_only": "dlf_upd_hsv",
    "detect_line_fast_updated_full": "dlf_upd_full",
    "detect_line_fast_updated_polyfit":    "polyfit",
    "detect_line_fast_updated_linregress": "linreg",
    "detect_line_fast_updated_lstsq":      "lstsq",
    "detect_line_fast_updated_huber":      "huber",
    "detect_line_accurate": "dla",
    "detect_line_accurate_hsv_only":    "dla_hsv",
    "detect_line_accurate_full":    "dla_full",
}
METHOD_HATCH = {
    "detect_line_fast":                    "",
    "detect_line_fast_updated":            "//",
    "detect_line_fast_updated_polyfit":    "\\",
    "detect_line_fast_updated_linregress": "xx",
    "detect_line_fast_updated_lstsq":      "oo",
    "detect_line_fast_updated_huber":      "**",
}

COLOR_STYLE = {
    "yellow": "#E6B800",
    "white":  "#A0A0A0",
}
ROW_COLORS = ["yellow", "white"]

BASELINE = "detect_line_fast"


PCT_METRICS    = {"fn_pct", "fp_pct", "inp_pct", "total_pct", "delta_b_avg",
                  "x_error_50_avg", "x_error_60_avg", "x_error_70_avg", "x_error_80_avg"}
DEGREE_METRICS = {"delta_degrees_avg"}


def _draw_row(axes, df, methods, clr, bar_w, x_positions, y_tops, all_panels):
    bar_color = COLOR_STYLE[clr]

    for ax, (metric, label), y_top in zip(axes, all_panels, y_tops):
        is_pct    = metric in PCT_METRICS
        is_degree = metric in DEGREE_METRICS

        for mi, method in enumerate(methods):
            row = df[(df["method"] == method) & (df["color"] == clr)]
            if row.empty:
                continue
            val = float(row[metric].iloc[0])
            x   = x_positions[mi]

            ax.bar(x, val,
                   width=bar_w,
                   color=bar_color,
                   hatch=METHOD_HATCH.get(method, ""),
                   alpha=0.9,
                   edgecolor="black",
                   linewidth=0.8)

            fmt = f"{val:.1f}" if is_pct else f"{val:.3f}"
            ax.text(x + bar_w / 2, val + y_top * 0.02,
                    fmt, ha="center", va="bottom",
                    fontsize=6.5, rotation=45)

            # Дельта vs baseline (только для метрик точности, не для %)
            if not is_pct and method != BASELINE and BASELINE in methods:
                r_base = df[(df["method"] == BASELINE) & (df["color"] == clr)]
                if not r_base.empty:
                    v_base = float(r_base[metric].iloc[0])
                    if v_base != 0:
                        delta = (val - v_base) / v_base * 100
                        sign  = "+" if delta >= 0 else ""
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
        ax.set_ylim(0, y_top)
        if is_pct:
            ax.set_ylabel("%", fontsize=8)
        elif is_degree:
            ax.set_ylabel("°", fontsize=8)
        else:
            ax.set_ylabel("")
        ax.grid(axis="y", linestyle="--", alpha=0.4)


def main():
    df = pd.read_csv(CSV_PATH)
    df["total_pct"] = df["fn_pct"] + df["fp_pct"] + df["inp_pct"]

    methods = [m for m in METHOD_ORDER if m in df["method"].unique()]
    # Методов из CSV, которых нет в METHOD_ORDER, добавляем в конец
    extra = [m for m in df["method"].unique() if m not in METHOD_ORDER]
    methods += extra

    bar_w      = 0.5
    gap        = 0.2
    x_positions = [mi * (bar_w + gap) for mi in range(len(methods))]

    all_panels = METRICS + METRICS_PCT

    # y_top — отдельно для каждой колонки (масштабы сильно разные)
    y_tops = []
    for metric, _ in all_panels:
        if metric in FIXED_YTOP:
            y_tops.append(FIXED_YTOP[metric])
        else:
            col_max = df[metric].max() if metric in df.columns else 1.0
            y_tops.append(col_max * 1.65)

    n_panels = len(all_panels)
    fig, axes = plt.subplots(2, n_panels, figsize=(n_panels * 4, 10))

    fig.suptitle("Сравнение методов детектирования — точность", fontsize=13)

    for ri, clr in enumerate(ROW_COLORS):
        row_axes = axes[ri]
        row_axes[0].set_ylabel(f"{clr}", fontsize=10)
        _draw_row(row_axes, df, methods, clr, bar_w, x_positions, y_tops, all_panels)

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

    plt.tight_layout(rect=[0.01, 0.07, 0.99, 0.97], pad=2.0)
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight", pad_inches=0.3)
    print(f"График сохранён: {OUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
