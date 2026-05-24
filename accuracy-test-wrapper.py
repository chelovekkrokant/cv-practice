"""
Оценка качества детектора по разметке LabelMe.
Читает JSON из data/marked/, прогоняет детектор, считает метрики.
Сохраняет результаты в results/evaluation.csv и results/evaluation_summary.csv.
"""

import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

from example import ColorLine, ImageLineProcessingOptimized
from utils import METHODS as _METHODS_REGISTRY, puttext, white_balance

MARKED_DIR  = "data/marked"
DATA_DIR    = "data"
RESULTS_DIR = "results"
EVAL_CSV    = os.path.join(RESULTS_DIR, "accuracy.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "evaluation_summary.csv")

METHODS = [name for name, _ in _METHODS_REGISTRY]

# Y-координата (в пикселях) на которой считаем x_error
EVAL_Y_LIST = [0.5, 0.6, 0.7, 0.8]  # доли от высоты кадра
X_ERR_SUM_THRESHOLD = 50.0  # сумма x_error_50..80 в %; превышение → INP

DEBUG_DIR = "debug_photos/evaluate"

_DRAW_COLORS = {"yellow": (0, 220, 220), "white": (200, 200, 200)}
_ZONE_COLORS = {"yellow": (0, 200, 255), "white": (255, 180,  50)}
_GT_COLOR    = (0, 220, 0)    # линия из разметки LabelMe
_REF_COLOR   = (160, 160, 160) # горизонтальные референсные линии
_ERR_COLOR   = (0, 60, 255)   # отрезок ошибки

EVAL_FIELDS = [
    "method", "frame_id", "color", "has_json",
    "fn", "fp", "inp", "quality_ok",
    "gt_k", "gt_b",
    "det_k", "det_b",
    "delta_k", "delta_degrees", "delta_b",
    "x_error_50", "x_error_60", "x_error_70", "x_error_80",
    "x_err_sum",
    "det_valid", "gt_valid",
]

SUMMARY_FIELDS = [
    "method", "color", "n_frames", "n_both_valid",
    "n_fn", "fn_pct", "n_fp", "fp_pct", "n_inp", "inp_pct",
    "delta_k_avg",       "delta_k_median",       "delta_k_max",
    "delta_degrees_avg", "delta_degrees_median",  "delta_degrees_max",
    "delta_b_avg",       "delta_b_median",        "delta_b_max",
    "x_error_50_avg", "x_error_60_avg", "x_error_70_avg", "x_error_80_avg",
    "x_error_50_median", "x_error_60_median", "x_error_70_median", "x_error_80_median",
]


def line_kb_from_points(p1, p2):
    """Восстановить k, b из двух точек: x = k*y + b"""
    x1, y1 = p1
    x2, y2 = p2
    if abs(y2 - y1) < 1e-5:
        return None, None
    k = (x2 - x1) / (y2 - y1)
    b = x1 - k * y1
    return float(k), float(b)


def parse_labelme_json(json_path):
    """Вернуть {color_name: (k, b)} из JSON LabelMe."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    # Маппинг коротких меток на полные названия
    LABEL_MAP = {
        "y": "yellow", "yellow": "yellow",
        "w": "white",  "white":  "white",
    }

    result = {}
    for shape in data["shapes"]:
        label = LABEL_MAP.get(shape["label"].lower())  # ← маппинг
        if label is None:
            continue
        pts = shape["points"]
        if len(pts) < 2:
            continue
        k, b = line_kb_from_points(pts[0], pts[1])
        if k is not None:
            result[label] = (k, b)
    return result


def ask_yes_no(prompt: str) -> bool:
    while True:
        ans = input(f"{prompt} [y/n]: ").strip().lower()
        if ans in ("y", "yes", "да"):
            return True
        if ans in ("n", "no", "нет"):
            return False
        print("  Введите y или n.")


def render_evaluate_debug(image: np.ndarray, debug_data: dict,
                           method_name: str) -> np.ndarray:
    """
    debug_data: {color_name: {model, detector, gt_k, gt_b, det_b_full, row}}
    Возвращает аннотированный кадр в стиле runner.py + метрики точности.
    """
    dbg = image.copy()
    h, w = image.shape[:2]

    # Полупрозрачные прямоугольники ROI (как в runner.py)
    for color_name, data in debug_data.items():
        det     = data["detector"]
        overlay = dbg.copy()
        cv2.rectangle(overlay, (det.x1, det.y1), (det.x2, det.y2),
                      _ZONE_COLORS[color_name], -1)
        dbg = cv2.addWeighted(overlay, 0.25, dbg, 0.75, 0)

    # Горизонтальные референсные линии 50/60/70/80%
    for pct in EVAL_Y_LIST:
        y_ref = int(h * pct)
        cv2.line(dbg, (0, y_ref), (w, y_ref), _REF_COLOR, 1)
        puttext(dbg, f"{int(pct*100)}%", (3, y_ref - 3), scale=0.35)

    text_x = {"yellow": 10, "white": w // 2 + 10}

    for color_name, data in debug_data.items():
        model      = data["model"]
        det        = data["detector"]
        gt_k       = data["gt_k"]
        gt_b       = data["gt_b"]
        det_b_full = data["det_b_full"]
        row        = data["row"]
        gt_valid   = gt_k is not None
        det_valid  = model["valid"]
        dc         = _DRAW_COLORS[color_name]
        tx, ty     = text_x[color_name], 20

        # Статус
        quality_ok = row.get("quality_ok", False)
        if gt_valid and det_valid and quality_ok:
            status_txt = "found (ok)"
        elif gt_valid and det_valid and not quality_ok:
            status_txt = "found (inp)"
        elif not gt_valid and det_valid:
            status_txt = "found (fp)"
        elif gt_valid and not det_valid:
            status_txt = "not found (fn)"
        else:
            status_txt = "not found (ok)"
        puttext(dbg, status_txt, (tx, ty), scale=0.48, thickness=2)
        ty += 22

        puttext(dbg, f"[{method_name}] {color_name}", (tx, ty), scale=0.42)
        ty += 18

        # Scan-lines (как в runner.py)
        for y in model["scan_ys_full"]:
            cv2.line(dbg, (det.x1, y), (det.x2, y), (255, 0, 0), 1)

        # Детектированная линия
        if det_valid:
            for x, y in model["pts"]:
                cv2.circle(dbg, (int(x), int(y)), 4, (0, 255, 255), -1)
            x1l, y1l, x2l, y2l = model["line"]
            cv2.line(dbg, (x1l, y1l), (x2l, y2l), dc, 2)
            angle_det = float(np.degrees(np.arctan(model["k"])))
            puttext(dbg, f"det k={model['k']:.3f} ({angle_det:.1f}deg)", (tx, ty), scale=0.40)
            ty += 16
        else:
            puttext(dbg, "det: not found", (tx, ty), scale=0.40)
            ty += 16

        # GT-линия из LabelMe
        if gt_valid:
            x_gt_top = int(gt_k * det.y1 + gt_b)
            x_gt_bot = int(gt_k * det.y2 + gt_b)
            cv2.line(dbg, (x_gt_top, det.y1), (x_gt_bot, det.y2), _GT_COLOR, 2)
            angle_gt = float(np.degrees(np.arctan(gt_k)))
            puttext(dbg, f"gt  k={gt_k:.3f} ({angle_gt:.1f}deg)", (tx, ty), scale=0.40)
            ty += 16

        # Дельта
        if gt_valid and det_valid and row.get("delta_degrees", "") != "":
            puttext(dbg,
                     f"delta={row['delta_degrees']:.2f}deg  db={row['delta_b']:.1f}%h",
                     (tx, ty), scale=0.40)
            ty += 16
            x_err_sum = row.get("x_err_sum", "")
            if x_err_sum != "":
                puttext(dbg, f"x_err_sum={x_err_sum:.1f}%", (tx, ty), scale=0.40)
                ty += 16

        # Ошибки на референсных линиях
        if gt_valid and det_valid and det_b_full is not None:
            for pct in EVAL_Y_LIST:
                y_ref     = int(h * pct)
                x_det_ref = int(model["k"] * y_ref + det_b_full)
                x_gt_ref  = int(gt_k * y_ref + gt_b)
                err_pct   = abs(x_det_ref - x_gt_ref) / w * 100
                xd = max(0, min(w - 1, x_det_ref))
                xg = max(0, min(w - 1, x_gt_ref))
                cv2.circle(dbg, (xd, y_ref), 4, dc, -1)
                cv2.circle(dbg, (xg, y_ref), 4, _GT_COLOR, -1)
                if abs(xd - xg) > 1:
                    cv2.line(dbg, (xg, y_ref), (xd, y_ref), _ERR_COLOR, 2)
                lx = max(5, min(w - 55, (xg + xd) // 2))
                puttext(dbg, f"{err_pct:.1f}%", (lx, y_ref - 5), scale=0.35)

    return dbg


def _eval_method(method: str, image_paths, rows: list, summary_rows: list,
                 is_debug: bool = False, use_wb: bool = False, use_hsv: bool = False) -> None:
    """Прогнать один метод по всем изображениям, дописать в rows и summary_rows."""
    print(f"\n--- Метод: {method} ---")

    debug_dir = os.path.join(DEBUG_DIR, method)
    if is_debug:
        os.makedirs(debug_dir, exist_ok=True)

    n_fn  = {ColorLine.yellow: 0, ColorLine.white: 0}
    n_fp  = {ColorLine.yellow: 0, ColorLine.white: 0}
    n_inp = {ColorLine.yellow: 0, ColorLine.white: 0}

    for img_path in image_paths:
        frame_id = img_path.stem

        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  [ПРОПУСК] не удалось загрузить {img_path}")
            continue

        if use_wb:
            image = white_balance(image)

        h, w = image.shape[:2]

        json_path = Path(MARKED_DIR) / (frame_id + ".json")
        has_json  = json_path.exists()
        gt_lines  = parse_labelme_json(json_path) if has_json else {}

        debug_data = {}  # color_name -> {model, detector, gt_k, gt_b, det_b_full, row}

        for color_enum, color_name in [(ColorLine.yellow, "yellow"),
                                        (ColorLine.white,  "white")]:
            gt_k, gt_b = gt_lines.get(color_name, (None, None))
            gt_valid   = gt_k is not None

            detector = ImageLineProcessingOptimized(width=w, height=h, color=color_enum)
            model    = detector.process(image, detect_method=method, frame_id=frame_id, use_hsv=use_hsv)

            det_valid = model["valid"]
            det_k     = model["k"]
            det_b     = model["b"]

            is_fn = gt_valid and not det_valid
            is_fp = not gt_valid and det_valid
            if is_fn:
                n_fn[color_enum] += 1
            if is_fp:
                n_fp[color_enum] += 1

            det_b_full = (det_b - det_k * detector.y1 + detector.x1) if det_valid else None

            row = {
                "method":    method,
                "frame_id":  frame_id,
                "color":     color_name,
                "has_json":  has_json,
                "gt_k":      round(gt_k,       4) if gt_valid  else "",
                "gt_b":      round(gt_b,       1) if gt_valid  else "",
                "det_k":     round(det_k,      4) if det_valid else "",
                "det_b":     round(det_b_full, 1) if det_valid else "",
                "det_valid": det_valid,
                "gt_valid":  gt_valid,
                "fn":        is_fn,
                "fp":        is_fp,
                "inp":       False,
                "quality_ok": False,
                "x_err_sum": "",
                "delta_k":       "",
                "delta_degrees": "",
                "delta_b":       "",
            }

            for pct in EVAL_Y_LIST:
                row[f"x_error_{int(pct*100)}"] = ""

            if gt_valid and det_valid:
                row["delta_k"] = round(abs(det_k - gt_k), 4)
                row["delta_degrees"] = round(
                    abs(np.degrees(np.arctan(det_k)) - np.degrees(np.arctan(gt_k))), 2
                )
                row["delta_b"] = round(abs(det_b_full - gt_b) / h * 100, 2)

                for pct in EVAL_Y_LIST:
                    y_px  = h * pct
                    x_gt  = gt_k  * y_px + gt_b
                    x_det = det_k * y_px + det_b_full
                    row[f"x_error_{int(pct*100)}"] = round(abs(x_det - x_gt) / w * 100, 2)

                x_err_sum = sum(row[f"x_error_{int(pct*100)}"] for pct in EVAL_Y_LIST)
                row["x_err_sum"] = round(x_err_sum, 2)
                is_inp = x_err_sum > X_ERR_SUM_THRESHOLD
                row["inp"]        = is_inp
                row["quality_ok"] = not is_inp
                if is_inp:
                    n_inp[color_enum] += 1

            rows.append(row)

            if is_debug:
                debug_data[color_name] = {
                    "model":      model,
                    "detector":   detector,
                    "gt_k":       gt_k,
                    "gt_b":       gt_b,
                    "det_b_full": det_b_full,
                    "row":        row,
                }

            if not has_json:
                status = f"[нет JSON] det={det_valid}" + (" ← ЛОЖНОЕ СРАБАТЫВАНИЕ" if det_valid else "")
            else:
                status = "✓" if (gt_valid and det_valid) else f"gt={gt_valid} det={det_valid}"
            print(f"  {frame_id} [{color_name}]: {status}")

        if is_debug:
            dbg = render_evaluate_debug(image, debug_data, method)
            cv2.imwrite(os.path.join(debug_dir, f"debug_{frame_id}.jpg"), dbg)

    print(f"  FN : yellow={n_fn[ColorLine.yellow]}  white={n_fn[ColorLine.white]}")
    print(f"  FP : yellow={n_fp[ColorLine.yellow]}  white={n_fp[ColorLine.white]}")
    print(f"  INP: yellow={n_inp[ColorLine.yellow]}  white={n_inp[ColorLine.white]}")

    # Summary для этого метода
    for color_enum, color_name in [(ColorLine.yellow, "yellow"), (ColorLine.white, "white")]:
        color_rows   = [r for r in rows if r["method"] == method and r["color"] == color_name]
        both_valid   = [r for r in color_rows if r["det_valid"] and r["gt_valid"]]
        quality_rows = [r for r in color_rows if r.get("quality_ok")]

        if not color_rows:
            continue

        def vals(key):
            return [float(r[key]) for r in quality_rows if r[key] != ""]

        n  = len(color_rows)
        sr = {
            "method":       method,
            "color":        color_name,
            "n_frames":     n,
            "n_both_valid": len(both_valid),
            "n_fn":         n_fn[color_enum],
            "fn_pct":       round(n_fn[color_enum]  / n * 100, 1),
            "n_fp":         n_fp[color_enum],
            "fp_pct":       round(n_fp[color_enum]  / n * 100, 1),
            "n_inp":        n_inp[color_enum],
            "inp_pct":      round(n_inp[color_enum] / n * 100, 1),
        }

        for key in ("delta_k", "delta_degrees", "delta_b"):
            v = vals(key)
            if v:
                sr[f"{key}_avg"]    = round(np.mean(v),   4)
                sr[f"{key}_median"] = round(np.median(v), 4)
                sr[f"{key}_max"]    = round(np.max(v),    4)
            else:
                sr[f"{key}_avg"] = sr[f"{key}_median"] = sr[f"{key}_max"] = ""

        for pct in EVAL_Y_LIST:
            k = f"x_error_{int(pct*100)}"
            v = vals(k)
            if v:
                sr[f"{k}_avg"]    = round(np.mean(v),   2)
                sr[f"{k}_median"] = round(np.median(v), 2)
            else:
                sr[f"{k}_avg"] = sr[f"{k}_median"] = ""

        summary_rows.append(sr)

        print(f"  [{color_name}]  n={n}  both_valid={len(both_valid)}  quality={len(quality_rows)}")
        print(f"    FN={sr['n_fn']}({sr['fn_pct']}%)  "
              f"FP={sr['n_fp']}({sr['fp_pct']}%)  "
              f"INP={sr['n_inp']}({sr['inp_pct']}%)")
        if quality_rows:
            print(f"    delta_k   : avg={sr['delta_k_avg']:.4f}  "
                  f"median={sr['delta_k_median']:.4f}  max={sr['delta_k_max']:.4f}")
            print(f"    delta_deg : avg={sr['delta_degrees_avg']:.2f}deg  "
                  f"median={sr['delta_degrees_median']:.2f}deg  max={sr['delta_degrees_max']:.2f}deg")
            print(f"    delta_b   : avg={sr['delta_b_avg']:.2f}%  "
                  f"median={sr['delta_b_median']:.2f}%  max={sr['delta_b_max']:.2f}%")
            for pct in EVAL_Y_LIST:
                k = f"x_error_{int(pct*100)}"
                print(f"    {k}: avg={sr[f'{k}_avg']:.1f}%  median={sr[f'{k}_median']:.1f}%")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = sorted(
        p for p in Path(MARKED_DIR).iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if not image_paths:
        print(f"Изображения не найдены в {MARKED_DIR}")
        return

    n_json = len(list(Path(MARKED_DIR).glob("*.json")))
    print(f"Найдено картинок: {len(image_paths)},  JSON-файлов: {n_json}")
    print(f"Методы для оценки: {METHODS}")

    is_debug = ask_yes_no("Debug-режим (сохранение фото)")
    use_wb   = ask_yes_no("Баланс белого (white-patch retinex)")
    use_hsv  = ask_yes_no("HSV-маска (вместо BGR)")

    rows: list[dict] = []
    summary_rows: list[dict] = []

    for method in METHODS:
        _eval_method(method, image_paths, rows, summary_rows,
                     is_debug=is_debug, use_wb=use_wb, use_hsv=use_hsv)

    with open(EVAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EVAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nПодробные результаты → {EVAL_CSV}")

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Сводка → {SUMMARY_CSV}")
    if is_debug:
        print(f"Debug-фото → {DEBUG_DIR}/{{метод}}/debug_{{frame_id}}.jpg")


if __name__ == "__main__":
    main()