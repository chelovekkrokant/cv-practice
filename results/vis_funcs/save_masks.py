"""
Читает кадры из data/marked/, применяет цветовую маску для жёлтого и белого,
сохраняет дебаг-фото в evaluate/yellow_mask/ и evaluate/white_mask/.
Опционально: баланс белого по самому светлому участку (white-patch retinex).
"""

import os
from pathlib import Path

import cv2
import numpy as np

from example import ColorLine, ImageLineProcessingOptimized

MARKED_DIR = "data/marked"
BALANCED_DIR = "debug_photos/evaluate/balanced"
OUT_DIRS = {
    "yellow": "debug_photos/evaluate/yellow_mask",
    "white":  "debug_photos/evaluate/white_mask",
}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def ask_yes_no(prompt: str) -> bool:
    while True:
        ans = input(f"{prompt} [y/n]: ").strip().lower()
        if ans in ("y", "yes", "да"):
            return True
        if ans in ("n", "no", "нет"):
            return False
        print("  Введите y или n.")


def white_balance(image: np.ndarray) -> np.ndarray:
    """White-patch retinex: нормируем каждый канал по его максимуму."""
    result = image.astype(np.float32)
    for c in range(3):
        max_val = result[:, :, c].max()
        if max_val > 0:
            result[:, :, c] *= 255.0 / max_val
    return np.clip(result, 0, 255).astype(np.uint8)


def save_mask_debug(image: np.ndarray, detector: ImageLineProcessingOptimized,
                    out_path: str, use_hsv: bool = False) -> None:
    roi = image[detector.y1:detector.y2, detector.x1:detector.x2]
    if use_hsv:
        roi_converted = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(roi_converted, detector.lower, detector.upper)
    else:
        lower, upper = detector._color_bounds()
        mask = cv2.inRange(roi, lower, upper)

    out = np.zeros(image.shape[:2], dtype=np.uint8)
    out[detector.y1:detector.y2, detector.x1:detector.x2] = mask

    label = os.path.basename(out_path)
    cv2.putText(out, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0,   4)
    cv2.putText(out, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)

    cv2.imwrite(out_path, out)


def main():
    use_wb  = ask_yes_no("Баланс белого (white-patch retinex)")
    use_hsv = ask_yes_no("HSV-маска (вместо BGR)")

    if use_wb:
        os.makedirs(BALANCED_DIR, exist_ok=True)

    for d in OUT_DIRS.values():
        os.makedirs(d, exist_ok=True)

    image_paths = sorted(
        p for p in Path(MARKED_DIR).iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if not image_paths:
        print(f"Изображения не найдены в {MARKED_DIR}")
        return

    print(f"Найдено: {len(image_paths)} изображений")

    for img_path in image_paths:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  [ПРОПУСК] {img_path}")
            continue

        frame_id = img_path.stem

        if use_wb:
            image = white_balance(image)
            cv2.imwrite(os.path.join(BALANCED_DIR, f"{frame_id}.jpg"), image)

        h, w = image.shape[:2]

        for color_enum, color_name in [(ColorLine.yellow, "yellow"), (ColorLine.white, "white")]:
            detector = ImageLineProcessingOptimized(width=w, height=h, color=color_enum)
            out_path = os.path.join(OUT_DIRS[color_name], f"{frame_id}.jpg")
            save_mask_debug(image, detector, out_path, use_hsv=use_hsv)

        print(f"  {frame_id}")

    print("\nГотово:")
    if use_wb:
        print(f"  balanced: {BALANCED_DIR}/")
    for color_name, d in OUT_DIRS.items():
        print(f"  {color_name}: {d}/")


if __name__ == "__main__":
    main()