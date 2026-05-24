"""
Сравнение старой и новой цветовой схемы по FN/FP/INP.
Читает results/accuracy_color_comparison.csv:
  - строки 1–4: старая схема
  - строки 5–8: новая схема (разделены пустой строкой)
Сохраняет results/color_scheme_comparison.png.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

CSV_PATH = "results/accuracy_color_comparison.csv"
OUT_PATH = "results/color_scheme_comparison.png"

METRICS_PCT = [
    ("fn_pct",   "FN %"),
    ("fp_pct",   "FP %"),
    ("inp_pct",  "INP %"),
    ("total_pct", "FN+FP+INP %"),
]

METHOD_LABELS = {
    "detect_line_fast":             "dlf",
    "detect_line_fast_updated": "updated",
    "detect_line_fast_updated_huber": "huber",
    "detect_line_accurate": "accurate",
}

SCHEME_COLORS = {
    "old": "#B0B0B0",
    "new": "#4C9BE8",
}
SCHEME_LABELS = {
    "old": "старая схема",
    "new": "новая схема",
}

METHOD_HATCH = {
    "detect_line_fast":             "",
    "detect_line_fast_updated_huber": "//",
}

ROW_COLORS = ["yellow", "white"]
COLOR_STYLE = {"yellow": "#E6B800", "white": "#A0A0A0"}

FIXED_YTOP = 100


def load_csv(path: str):
    chunks = []
    current = []
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip()
        for line in f:
            if line.strip() == "":
                if current:
                    chunks.append(current)
                    current = []
            else:
                current.append(line)
        if current:
            chunks.append(current)

    import io
    dfs = []
    for i, chunk in enumerate(chunks):
        df = pd.read_csv(io.StringIO(header + "\n" + "".join(chunk)))
        df["scheme"] = "old" if i == 0 else "new"
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def _draw_panel(ax, df, methods, schemes, color_name, metric, label, ytop=FIXED_YTOP):
    bar_w  = 0.18
    gap    = 0.08
    group_gap = 0.3

    group_w = len(methods) * (bar_w + gap) - gap
    x_starts = [i * (group_w + group_gap) for i in range(len(schemes))]

    for si, scheme in enumerate(schemes):
        for mi, method in enumerate(methods):
            row = df[(df["scheme"] == scheme) &
                     (df["method"] == method) &
                     (df["color"] == color_name)]
            if row.empty:
                continue
            val = float(row[metric].iloc[0])
            x   = x_starts[si] + mi * (bar_w + gap)

            ax.bar(x, val,
                   width=bar_w,
                   color=SCHEME_COLORS[scheme],
                   hatch=METHOD_HATCH.get(method, ""),
                   edgecolor="black",
                   linewidth=0.8,
                   alpha=0.9)
            ax.text(x + bar_w / 2, val + ytop * 0.02,
                    f"{val:.1f}", ha="center", va="bottom",
                    fontsize=7, rotation=45)

            # Дельта новой схемы vs старой
            if scheme == "new":
                row_old = df[(df["scheme"] == "old") &
                             (df["method"] == method) &
                             (df["color"] == color_name)]
                if not row_old.empty:
                    v_old = float(row_old[metric].iloc[0])
                    if v_old != 0:
                        delta = (val - v_old) / v_old * 100
                        sign  = "+" if delta >= 0 else ""
                        # для FN/FP/INP меньше = лучше
                        ann_color = "green" if delta < 0 else "red"
                        ax.text(x + bar_w / 2, -0.07,
                                f"{sign}{delta:.0f}%",
                                ha="center", va="top", fontsize=6.5,
                                color=ann_color, fontweight="bold",
                                transform=ax.get_xaxis_transform(), clip_on=False)

        # Подпись группы (схемы)
        group_center = x_starts[si] + group_w / 2
        ax.text(group_center, -ytop * 0.09,
                SCHEME_LABELS[scheme],
                ha="center", va="top", fontsize=8, fontweight="bold",
                transform=ax.get_xaxis_transform(), clip_on=False)

    # Разделительная линия между группами
    if len(x_starts) > 1:
        sep_x = (x_starts[0] + group_w + x_starts[1]) / 2
        ax.axvline(sep_x, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    ax.set_xlim(-bar_w, x_starts[-1] + group_w + bar_w)
    ax.set_xticks([])
    ax.set_ylim(0, ytop)
    ax.set_title(label, fontsize=11)
    ax.set_ylabel("%", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def main():
    df      = load_csv(CSV_PATH)
    df["total_pct"] = df["fn_pct"] + df["fp_pct"] + df["inp_pct"]
    schemes = ["old", "new"]
    methods = [m for m in METHOD_LABELS if m in df["method"].unique()]

    n_panels = len(METRICS_PCT)
    fig, axes = plt.subplots(2, n_panels, figsize=(n_panels * 4, 9))
    fig.suptitle("Влияние цветовой схемы на качество детектирования", fontsize=13)

    for ri, color_name in enumerate(ROW_COLORS):
        for ci, (metric, label) in enumerate(METRICS_PCT):
            ax = axes[ri][ci]
            _draw_panel(ax, df, methods, schemes, color_name, metric, label)
        # Подпись строки цветом разметки
        color_hex = COLOR_STYLE[color_name]
        axes[ri][0].annotate(
            color_name,
            xy=(0, 0.5), xycoords="axes fraction",
            xytext=(-0.22, 0.5), textcoords="axes fraction",
            ha="right", va="center",
            fontsize=13, fontweight="bold",
            color=color_hex,
            annotation_clip=False,
            rotation=90,
        )

    # Легенда методов
    method_handles = [
        mpatches.Patch(facecolor="#888", hatch=METHOD_HATCH.get(m, ""),
                       edgecolor="black", label=METHOD_LABELS.get(m, m), alpha=0.9)
        for m in methods
    ]
    # Легенда схем
    scheme_handles = [
        mpatches.Patch(facecolor=SCHEME_COLORS[s], edgecolor="black",
                       label=SCHEME_LABELS[s], alpha=0.9)
        for s in schemes
    ]

    fig.legend(handles=scheme_handles + method_handles,
               loc="lower center", ncol=len(scheme_handles) + len(method_handles),
               fontsize=9, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0.01, 0.08, 0.99, 0.97], pad=2.0)
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight", pad_inches=0.3)
    print(f"График сохранён: {OUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()