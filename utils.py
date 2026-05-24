import cv2
import numpy as np

METHODS: list[tuple[str, str]] = [
    ("detect_line_fast",                    "полная маска, cv2.fitLine L2"),
    ("detect_line_fast_updated",            "строчная маска, cv2.fitLine L2"),
    ("detect_line_fast_updated_polyfit",    "строчная маска, np.polyfit"),
    ("detect_line_fast_updated_linregress", "строчная маска, scipy.linregress"),
    ("detect_line_fast_updated_lstsq",      "строчная маска, ручной МНК"),
    ("detect_line_fast_updated_huber",      "строчная маска, cv2.fitLine Huber"),
    ("detect_line_accurate",                "широкий прогон + MAD-фильтр + Huber"),
    ("detect_line_accurate_no_mad",         "широкий прогон + Huber, без MAD"),
    ("detect_line_accurate_no_perspective", "широкий прогон + MAD, без перспективы"),
]

# Баланс белого
def white_balance(image: np.ndarray) -> np.ndarray:
    result = image.astype(np.float32)
    for c in range(3):
        max_val = result[:, :, c].max()
        if max_val > 0:
            result[:, :, c] *= 255.0 / max_val
    return np.clip(result, 0, 255).astype(np.uint8)

# Наложить текст
def puttext(img, text, pos, scale=0.5, thickness=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness + 2)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness)
