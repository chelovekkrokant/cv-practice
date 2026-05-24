import csv
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from example import ColorLine, ImageLineProcessingOptimized
from utils import METHODS, puttext, white_balance

DATA_DIR    = "data"
DEBUG_DIR   = "debug_photos"
RESULTS_DIR = "results"
SUMMARY_CSV = os.path.join(RESULTS_DIR, "time.csv")
EXTENSIONS  = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

SUMMARY_FIELDS = [
    "timestamp", "method", "color", "n_frames", "valid_pct",
    "wb_avg",     "wb_min",     "wb_max",
    "roi_avg",    "roi_min",    "roi_max",
    "hsv_avg",    "hsv_min",    "hsv_max",
    "mask_avg",   "mask_min",   "mask_max",
    "detect_avg", "detect_min", "detect_max",
    "total_avg",  "total_min",  "total_max",
]

COLORS = [
    (ColorLine.yellow, (0, 220, 220)),
    (ColorLine.white,  (200, 200, 200)),
]

# METHODS imported from utils — единый реестр для всех скриптов.


# ---------------------------------------------------------------------------
# Интерактивный выбор параметров запуска
# ---------------------------------------------------------------------------

def ask_method() -> str:
    print("Выберите метод обработки:")
    for i, (name, label) in enumerate(METHODS, 1):
        print(f"  {i}. {name} — {label}")
    n = len(METHODS)
    while True:
        ans = input(f"Метод [1-{n}]: ").strip()
        if ans.isdigit() and 1 <= int(ans) <= n:
            return METHODS[int(ans) - 1][0]
        print(f"  Введите число от 1 до {n}.")


def ask_debug() -> bool:
    while True:
        ans = input("Debug-режим (сохранение полноразмерных фото) [y/n]: ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("  Введите y или n.")


def ask_wb() -> bool:
    while True:
        ans = input("Баланс белого (white-patch retinex) [y/n]: ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("  Введите y или n.")


def ask_hsv() -> bool:
    while True:
        ans = input("HSV-маска (вместо BGR) [y/n]: ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("  Введите y или n.")


# ---------------------------------------------------------------------------
# Debug-визуализация на полноразмерном кадре
# ---------------------------------------------------------------------------

def draw_debug_overlay(image, model, detector, line_color, text_x, text_y_start, method_name):
    for y in model["scan_ys_full"]:
        cv2.line(image, (detector.x1, y), (detector.x2, y), (255, 0, 0), 1)

    if not model["valid"]:
        for i, label in enumerate([
            f"[{method_name}]",
            f"{detector.color.name}: not found",
        ]):
            puttext(image, label, (text_x, text_y_start + i * 22), scale=0.55)
        return

    for x, y in model["pts"]:
        cv2.circle(image, (int(x), int(y)), 4, (0, 255, 255), -1)

    x1, y1, x2, y2 = model["line"]
    cv2.line(image, (x1, y1), (x2, y2), line_color, 2)

    k, b = model["k"], model["b"]
    for i, label in enumerate([
        f"[{method_name}] {detector.color.name}",
        f"k={k:.3f}",
        f"b={b:.1f}",
    ]):
        puttext(image, label, (text_x, text_y_start + i * 22), scale=0.55)


# ---------------------------------------------------------------------------
# Сохранение результатов
# ---------------------------------------------------------------------------

def _append_summary(rows: list[dict]) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_header = not os.path.exists(SUMMARY_CSV)
    with open(SUMMARY_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Основной batch-тест
# ---------------------------------------------------------------------------

def test_batch(method_name: str, is_debug: bool, use_wb: bool = False, use_hsv: bool = False):
    print(f"\n=== BATCH-ТЕСТ  метод={method_name}  debug={is_debug}  wb={use_wb}  hsv={use_hsv} ===")

    image_paths = [
        p for p in Path(DATA_DIR).iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ] if Path(DATA_DIR).exists() else []

    if not image_paths:
        print(f"  папка '{DATA_DIR}' пуста или не найдена")
        return

    if is_debug:
        os.makedirs(DEBUG_DIR, exist_ok=True)

    print(f"  найдено изображений: {len(image_paths)}")

    timing_keys = ("wb_ms", "roi_ms", "hsv_ms", "mask_ms", "detect_ms", "total_ms")
    per_color_timings = {
        ColorLine.yellow: {k: [] for k in timing_keys},
        ColorLine.white:  {k: [] for k in timing_keys},
    }
    per_color_valid = {ColorLine.yellow: [], ColorLine.white: []}

    for img_path in sorted(image_paths):
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  [ПРОПУСК] {img_path.name}")
            continue

        h, w = image.shape[:2]
        print(f"  {img_path.name}:")

        t_wb0 = time.perf_counter()
        if use_wb:
            image = white_balance(image)
        wb_ms = (time.perf_counter() - t_wb0) * 1000
        print(f"    [wb    ] {wb_ms:.3f}ms")

        models    = {}
        detectors = {}

        for color, draw_color in COLORS:
            detector = ImageLineProcessingOptimized(width=w, height=h, color=color)
            model    = detector.process(image, detect_method=method_name,
                                        frame_id=img_path.stem, use_hsv=use_hsv)

            timings_ext = {**model["timings"], "wb_ms": wb_ms}
            for k in timing_keys:
                per_color_timings[color][k].append(timings_ext[k])
            per_color_valid[color].append(model["valid"])

            models[color]    = model
            detectors[color] = detector

            t = model["timings"]
            print(f"    [{color.name:6s}] roi={t['roi_ms']:.3f}ms  "
                  f"hsv={t['hsv_ms']:.3f}ms  "
                  f"mask={t['mask_ms']:.3f}ms  "
                  f"detect={t['detect_ms']:.3f}ms  "
                  f"total={t['total_ms']:.3f}ms  "
                  f"valid={model['valid']}")

        if is_debug:
            dbg = image.copy()

            ZONE_COLORS = {
                ColorLine.yellow: (0, 200, 255),
                ColorLine.white: (255, 180, 50),
            }

            overlay = dbg.copy()
            for color, _ in COLORS:
                det = detectors[color]
                overlay = dbg.copy()
                cv2.rectangle(overlay, (det.x1, det.y1), (det.x2, det.y2), ZONE_COLORS[color], -1)
                dbg = cv2.addWeighted(overlay, 0.25, dbg, 0.75, 0)
            dbg = cv2.addWeighted(overlay, 0.25, dbg, 0.75, 0)

            text_positions = {
                ColorLine.yellow: (10, 30),
                ColorLine.white: (w // 2 + 10, 30),
            }
            for color, draw_color in COLORS:
                tx, ty = text_positions[color]
                draw_debug_overlay(dbg, models[color], detectors[color], draw_color, tx, ty, method_name)
            cv2.imwrite(os.path.join(DEBUG_DIR, f"debug_{img_path.stem}.jpg"), dbg)

    # Итоговая статистика + сохранение в CSV
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n_yellow = len(per_color_timings[ColorLine.yellow]["total_ms"])
    n_white  = len(per_color_timings[ColorLine.white]["total_ms"])
    if n_yellow or n_white:
        print(f"\n  обработано кадров: {max(n_yellow, n_white)}  "
              f"(yellow={n_yellow}, white={n_white})")

        rows = []
        for color in (ColorLine.yellow, ColorLine.white):
            stats = per_color_timings[color]
            if not stats["total_ms"]:
                continue

            n      = len(stats["total_ms"])
            n_valid = sum(
                1 for v in per_color_valid[color] if v
            )

            print(f"  средние тайминги [{color.name}]:")
            row = {"timestamp": timestamp, "method": method_name,
                   "color": color.name, "n_frames": n,
                   "valid_pct": round(n_valid / n * 100, 1)}
            for key in timing_keys:
                vals = stats[key]
                avg, mn, mx = np.mean(vals), np.min(vals), np.max(vals)
                prefix = key.replace("_ms", "")
                row[f"{prefix}_avg"] = round(float(avg), 4)
                row[f"{prefix}_min"] = round(float(mn),  4)
                row[f"{prefix}_max"] = round(float(mx),  4)
                print(f"    {key:12s}: avg={avg:.3f}ms  "
                      f"min={mn:.3f}ms  max={mx:.3f}ms")
            rows.append(row)

        _append_summary(rows)
        print(f"\n  результаты сохранены → {SUMMARY_CSV}")


if __name__ == "__main__":
    method_name = ask_method()
    is_debug    = ask_debug()
    use_wb      = ask_wb()
    use_hsv     = ask_hsv()
    test_batch(method_name, is_debug, use_wb=use_wb, use_hsv=use_hsv)
    print("\n=== ГОТОВО ===")
