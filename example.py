import os
from enum import Enum
import numpy as np
import cv2
import math
import time
from scipy.stats import linregress

IS_NP_WHERE = False
IS_MEDIAN   = False

# ROI границы (доля от высоты/ширины кадра)
ROI_Y_START     = 0.45   # верхняя граница ROI (от высоты кадра)
ROI_Y_END       = 0.95   # нижняя граница ROI (от высоты кадра)

ROWS_NUMBER     = 11

# Границы сканируемых строк внутри ROI (доля от высоты ROI)
# SCAN_Y_START    = 0.45   # верхняя граница сканирования
# SCAN_Y_END      = 0.95   # нижняя граница сканирования
SCAN_Y_START    = 0   # верхняя граница сканирования
SCAN_Y_END      = 0.99   # нижняя граница сканирования

# Границы отрезка линии внутри ROI (доля от высоты ROI)
LINE_Y_TOP      = 0.1   # верхняя точка отрезка
LINE_Y_BOTTOM   = 0.9   # нижняя точка отрезка

# Границы по горизонтали (доля от ширины кадра)
MIN_RUN_WIDTH      = 20  # фиксированный минимальный прогон (без учёта перспективы)
MIN_RUN_WIDTH_FAR  = 3   # минимальный прогон для далёких строк (верх ROI)
MIN_RUN_WIDTH_NEAR = 20  # минимальный прогон для ближних строк (низ ROI)

YELLOW_X_LEFT   = 0.0   # левая граница ROI для жёлтой линии
YELLOW_X_RIGHT  = 1.0   # правая граница ROI для жёлтой линии
WHITE_X_LEFT    = 0.0   # левая граница ROI для белой линии
WHITE_X_RIGHT   = 1.0   # правая граница ROI для белой линии
# YELLOW_X_LEFT   = 0.0   # левая граница ROI для жёлтой линии
# YELLOW_X_RIGHT  = 0.8   # правая граница ROI для жёлтой линии
# WHITE_X_LEFT    = 0.6   # левая граница ROI для белой линии
# WHITE_X_RIGHT   = 1.0   # правая граница ROI для белой линии


class ColorLine(Enum):
    yellow = 1
    white = 2


class ImageLineProcessingOptimized:
    def __init__(self, width, height, color: "ColorLine", save_debug_dir="debug_photos", debug: bool = False):
        self.width = width
        self.height = height
        self.color = color
        self.debug = debug
        self.save_debug_dir = save_debug_dir

        if debug and save_debug_dir:
            os.makedirs(self.save_debug_dir, exist_ok=True)

        if color == ColorLine.yellow:

            # self.lower_hsv = np.array([20, 80, 80])
            # self.upper_hsv = np.array([50, 255, 255])

            # self.lower_hsv = np.array([22, 20, 170])
            # self.upper_hsv = np.array([40, 160, 230])
            # self.lower_hsv = np.array([22, 20, 125])
            # self.upper_hsv = np.array([40, 160, 230])
            # self.lower_hsv = np.array([22, 40, 125])
            # self.upper_hsv = np.array([40, 160, 230])

            self.lower_hsv = np.array([22, 40, 150],   dtype=np.uint8)
            self.upper_hsv = np.array([40, 200, 230],  dtype=np.uint8)
            self.lower_bgr = np.array([0, 100, 120],   dtype=np.uint8)
            self.upper_bgr = np.array([180, 200, 180], dtype=np.uint8)
            self.left, self.right = YELLOW_X_LEFT, YELLOW_X_RIGHT
        else:
            # self.lower_hsv = np.array([0, 0, 200], dtype=np.uint8)
            # self.upper_hsv = np.array([180, 50, 255], dtype=np.uint8)

            self.lower_hsv = np.array([0, 0, 150],     dtype=np.uint8)
            self.upper_hsv = np.array([180, 45, 255],  dtype=np.uint8)
            self.lower_bgr = np.array([140, 140, 140], dtype=np.uint8)
            self.upper_bgr = np.array([255, 255, 255], dtype=np.uint8)
            self.left, self.right = WHITE_X_LEFT, WHITE_X_RIGHT

        self._roi_mask = None
        self.image = None
        self.x1 = int(self.width * self.left)
        self.x2 = int(self.width * self.right)
        self.y1 = int(self.height * ROI_Y_START)
        self.y2 = int(self.height * ROI_Y_END)

        roi_h = self.y2 - self.y1
        self.scan_ys = np.linspace(
            int(roi_h * SCAN_Y_START),
            int(roi_h * SCAN_Y_END),
            ROWS_NUMBER
        ).astype(int)

    def _get_roi_mask(self, target_shape=None):
        if self._roi_mask is None:
            mask = np.zeros((self.height, self.width), dtype=np.uint8)
            vertices = np.array([[
                (int(self.width * self.left),  int(self.height * ROI_Y_START)),
                (int(self.width * self.left),  int(self.height * ROI_Y_END)),
                (int(self.width * self.right), int(self.height * ROI_Y_END)),
                (int(self.width * self.right), int(self.height * ROI_Y_START)),
            ]], np.int32)
            cv2.fillPoly(mask, vertices, 255)
            self._roi_mask = mask

        if target_shape is not None:
            if target_shape[:2] != self._roi_mask.shape[:2]:
                return cv2.resize(self._roi_mask, (target_shape[1], target_shape[0]))

        return self._roi_mask

    def region_selection(self, color_mask):
        roi_mask = self._get_roi_mask(color_mask.shape)
        return cv2.bitwise_and(color_mask, roi_mask)

    # BUG: координаты возвращаются относительно ROI, а не исходного кадра
    def detect_line(self, binary, orig_image=None, frame_id=None):
        debug = self.debug

        if debug:
            dbg = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

        ys = self.scan_ys
        pts = []

        for y in ys:
            row = binary[y]
            xs = np.where(row > 0)[0]
            if len(xs) < 10:
                continue
            x = int(np.median(xs))
            pts.append((x, y))
            if debug:
                cv2.circle(dbg, (x, y), 4, (0, 255, 255), -1)

        if len(pts) < 2:
            if debug and self.save_debug_dir:
                name = f"no_line_{self.color.name}_{frame_id or 'unknown'}.jpg"
                cv2.imwrite(os.path.join(self.save_debug_dir, name), dbg)
            return None

        pts = np.array(pts, np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy, x0, y0 = vx[0], vy[0], x0[0], y0[0]

        if abs(vy) < 1e-5:
            return None

        roi_h = self.y2 - self.y1
        y1 = int(roi_h * LINE_Y_BOTTOM)
        y2 = int(roi_h * LINE_Y_TOP)
        x1 = int((y1 - y0) * vx / vy + x0)
        x2 = int((y2 - y0) * vx / vy + x0)

        if debug:
            cv2.line(dbg, (x1, y1), (x2, y2), (0, 0, 255), 3)
            for y in ys:
                cv2.line(dbg, (0, y), (self.width, y), (255, 0, 0), 1)
            k = float(vx / vy)
            angle = np.degrees(math.atan(k))
            text_y = 40
            step_y = 20
            for label in [
                f"angle={angle:.1f}",
                f"vx={vx:.2f}",
                f"vy={vy:.1f}",
                f"k=vx/vy={k:.2f}",
                f"angle_rad={math.atan(k):.2f}",
            ]:
                cv2.putText(dbg, label, (20, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                text_y += step_y

            if self.save_debug_dir:
                name = f"detect_{self.color.name}_{frame_id or 'unknown'}.jpg"
                cv2.imwrite(os.path.join(self.save_debug_dir, name), dbg)

        return (x1, y1, x2, y2), float(vx / vy), float(x0 - (vx / vy) * y0)

    def detect_line_fast(self, binary, frame_id=None):
        h, w = binary.shape
        ys = self.scan_ys
        pts_list = []

        for y in ys:
            row = binary[y]
            if IS_NP_WHERE:
                xs = np.where(row > 0)[0]
                if len(xs) < 5:
                    continue
                x = int(np.median(xs) if IS_MEDIAN else np.mean(xs))
            else:
                xs = cv2.findNonZero(row.reshape(1, -1))
                if xs is None or len(xs) < 5:
                    continue
                x = int(np.median(xs[:, 0, 0]) if IS_MEDIAN else np.mean(xs[:, 0, 0]))
            pts_list.append((x, int(y)))

        pts_full     = [(x + self.x1, y + self.y1) for x, y in pts_list]
        scan_ys_full = [int(y + self.y1) for y in ys]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        pts = np.array(pts_list, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy, x0, y0 = vx[0], vy[0], x0[0], y0[0]

        if abs(vy) < 1e-5:
            return None, None, None, pts_full, scan_ys_full

        y1 = int(h * LINE_Y_BOTTOM)
        y2 = int(h * LINE_Y_TOP)
        x1 = int((y1 - y0) * vx / vy + x0)
        x2 = int((y2 - y0) * vx / vy + x0)

        k = float(vx / vy)
        b = float(x0 - k * y0)

        return (x1 + self.x1, y1 + self.y1,
                x2 + self.x1, y2 + self.y1), k, b, pts_full, scan_ys_full

    def process(self, image, detect_method="detect_line_fast_updated", frame_id=None, use_hsv=False):
        t0 = time.perf_counter()
        roi = image[self.y1:self.y2, self.x1:self.x2]
        t1 = time.perf_counter()

        # if use_hsv:
        #     roi_m = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        #     lower, upper = self.lower, self.upper
        # else:
        #     roi_m = roi
        #     lower, upper = self._color_bounds()
        # t_hsv = time.perf_counter()
        #
        # if detect_method == "detect_line_fast":
        #     mask = cv2.inRange(roi_m, lower, upper)
        #     t2 = time.perf_counter()
        #     result = self.detect_line_fast(mask, frame_id=frame_id)
        # else:
        #     mask_rows = cv2.inRange(roi_m[self.scan_ys], lower, upper)
        #     t2 = time.perf_counter()
        #     result = getattr(self, detect_method)(mask_rows, frame_id=frame_id)

        if detect_method == "detect_line_fast":
            # полная маска нужна для итерации по scan_ys внутри метода
            if use_hsv:
                roi_m = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                lower, upper = self.lower_hsv, self.upper_hsv
            else:
                roi_m = roi
                lower, upper = self.lower_bgr, self.upper_bgr
            t_hsv = time.perf_counter()

            mask = cv2.inRange(roi_m, lower, upper)
            t2 = time.perf_counter()
            result = self.detect_line_fast(mask, frame_id=frame_id)
        else:
            # конвертируем только строки scan_ys, а не весь ROI
            selected_rows = roi[self.scan_ys]
            if use_hsv:
                roi_m_rows = cv2.cvtColor(selected_rows, cv2.COLOR_BGR2HSV)
                lower, upper = self.lower_hsv, self.upper_hsv
            else:
                roi_m_rows = selected_rows
                lower, upper = self.lower_bgr, self.upper_bgr
            t_hsv = time.perf_counter()

            mask_rows = cv2.inRange(roi_m_rows, lower, upper)
            t2 = time.perf_counter()
            result = getattr(self, detect_method)(mask_rows, frame_id=frame_id)


        line, k, b, pts_full, scan_ys_full = result
        t3 = time.perf_counter()

        return {
            "valid":        line is not None,
            "line":         line,
            "k":            k,
            "b":            b,
            "pts":          pts_full,
            "scan_ys_full": scan_ys_full,
            "timings": {
                "roi_ms":    (t1 - t0) * 1000,
                "hsv_ms":    (t_hsv - t1) * 1000,
                "mask_ms":   (t2 - t_hsv) * 1000,
                "detect_ms": (t3 - t2) * 1000,
                "total_ms":  (t3 - t0) * 1000,
            },
        }

    def detect_line_fast_updated(self, mask_rows, frame_id=None):
        h, w = mask_rows.shape
        ys = self.scan_ys
        pts_list = []

        for i in range(h):
            row = mask_rows[i]
            if IS_NP_WHERE:
                xs = np.where(row > 0)[0]
                if len(xs) < 5:
                    continue
                x = int(np.median(xs) if IS_MEDIAN else np.mean(xs))
            else:
                xs = cv2.findNonZero(row.reshape(1, -1))
                if xs is None or len(xs) < 5:
                    continue
                x = int(np.median(xs[:, 0, 0]) if IS_MEDIAN else np.mean(xs[:, 0, 0]))
            pts_list.append((x, int(ys[i])))

        pts_full      = [(x + self.x1, y + self.y1) for x, y in pts_list]
        scan_ys_full  = [int(y + self.y1) for y in ys]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        pts = np.array(pts_list, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy, x0, y0 = vx[0], vy[0], x0[0], y0[0]

        if abs(vy) < 1e-5:
            return None, None, None, pts_full, scan_ys_full

        roi_h = self.y2 - self.y1
        y1 = int(roi_h * LINE_Y_BOTTOM)
        y2 = int(roi_h * LINE_Y_TOP)
        x1 = int((y1 - y0) * vx / vy + x0)
        x2 = int((y2 - y0) * vx / vy + x0)

        k = float(vx / vy)
        b = float(x0 - k * y0)

        return (x1 + self.x1, y1 + self.y1,
                x2 + self.x1, y2 + self.y1), k, b, pts_full, scan_ys_full

    def detect_line_fast_updated_polyfit(self, mask_rows, frame_id=None):
        h, w = mask_rows.shape
        ys = self.scan_ys
        pts_list = []

        for i in range(h):
            row = mask_rows[i]
            xs = cv2.findNonZero(row.reshape(1, -1))
            if xs is None or len(xs) < 5:
                continue
            x = int(np.mean(xs[:, 0, 0]))
            pts_list.append((x, int(ys[i])))

        pts_full = [(x + self.x1, y + self.y1) for x, y in pts_list]
        scan_ys_full = [int(y + self.y1) for y in ys]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        xs_arr = np.array([p[0] for p in pts_list], dtype=np.float32)
        ys_arr = np.array([p[1] for p in pts_list], dtype=np.float32)

        # x = k*y + b
        k, b = np.polyfit(ys_arr, xs_arr, 1)

        roi_h = self.y2 - self.y1
        y1 = int(roi_h * LINE_Y_BOTTOM)
        y2 = int(roi_h * LINE_Y_TOP)
        x1 = int(k * y1 + b)
        x2 = int(k * y2 + b)

        return (x1 + self.x1, y1 + self.y1,
                x2 + self.x1, y2 + self.y1), float(k), float(b), pts_full, scan_ys_full

    def detect_line_fast_updated_linregress(self, mask_rows, frame_id=None):
        h, w = mask_rows.shape
        ys = self.scan_ys
        pts_list = []

        for i in range(h):
            row = mask_rows[i]
            xs = cv2.findNonZero(row.reshape(1, -1))
            if xs is None or len(xs) < 5:
                continue
            x = int(np.mean(xs[:, 0, 0]))
            pts_list.append((x, int(ys[i])))

        pts_full = [(x + self.x1, y + self.y1) for x, y in pts_list]
        scan_ys_full = [int(y + self.y1) for y in ys]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        xs_arr = np.array([p[0] for p in pts_list], dtype=np.float32)
        ys_arr = np.array([p[1] for p in pts_list], dtype=np.float32)

        # x = k*y + b
        result = linregress(ys_arr, xs_arr)
        k, b = result.slope, result.intercept

        roi_h = self.y2 - self.y1
        y1 = int(roi_h * LINE_Y_BOTTOM)
        y2 = int(roi_h * LINE_Y_TOP)
        x1 = int(k * y1 + b)
        x2 = int(k * y2 + b)

        return (x1 + self.x1, y1 + self.y1,
                x2 + self.x1, y2 + self.y1), float(k), float(b), pts_full, scan_ys_full

    def detect_line_fast_updated_lstsq(self, mask_rows, frame_id=None):
        h, w = mask_rows.shape
        ys = self.scan_ys
        pts_list = []

        for i in range(h):
            row = mask_rows[i]
            xs = cv2.findNonZero(row.reshape(1, -1))
            if xs is None or len(xs) < 5:
                continue
            x = int(np.mean(xs[:, 0, 0]))
            pts_list.append((x, int(ys[i])))

        pts_full = [(x + self.x1, y + self.y1) for x, y in pts_list]
        scan_ys_full = [int(y + self.y1) for y in ys]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        xs_arr = np.array([p[0] for p in pts_list], dtype=np.float32)
        ys_arr = np.array([p[1] for p in pts_list], dtype=np.float32)

        # Аналитическое МНК: x = k*y + b
        # k = (n*Σxy - Σy*Σx) / (n*Σy² - (Σy)²)
        # b = (Σx - k*Σy) / n
        n = len(ys_arr)
        sum_y = ys_arr.sum()
        sum_x = xs_arr.sum()
        sum_yy = (ys_arr * ys_arr).sum()
        sum_xy = (ys_arr * xs_arr).sum()

        denom = n * sum_yy - sum_y ** 2
        if abs(denom) < 1e-5:
            return None, None, None, pts_full, scan_ys_full

        k = (n * sum_xy - sum_y * sum_x) / denom
        b = (sum_x - k * sum_y) / n

        roi_h = self.y2 - self.y1
        y1 = int(roi_h * LINE_Y_BOTTOM)
        y2 = int(roi_h * LINE_Y_TOP)
        x1 = int(k * y1 + b)
        x2 = int(k * y2 + b)

        return (x1 + self.x1, y1 + self.y1,
                x2 + self.x1, y2 + self.y1), float(k), float(b), pts_full, scan_ys_full

    def detect_line_fast_updated_huber(self, mask_rows, frame_id=None):
        h, w = mask_rows.shape
        ys = self.scan_ys
        pts_list = []

        for i in range(h):
            row = mask_rows[i]
            xs = cv2.findNonZero(row.reshape(1, -1))
            if xs is None or len(xs) < 5:
                continue
            x = int(np.mean(xs[:, 0, 0]))
            pts_list.append((x, int(ys[i])))

        pts_full = [(x + self.x1, y + self.y1) for x, y in pts_list]
        scan_ys_full = [int(y + self.y1) for y in ys]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        pts = np.array(pts_list, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
        vx, vy, x0, y0 = vx[0], vy[0], x0[0], y0[0]

        if abs(vy) < 1e-5:
            return None, None, None, pts_full, scan_ys_full

        roi_h = self.y2 - self.y1
        y1 = int(roi_h * LINE_Y_BOTTOM)
        y2 = int(roi_h * LINE_Y_TOP)
        x1 = int((y1 - y0) * vx / vy + x0)
        x2 = int((y2 - y0) * vx / vy + x0)

        k = float(vx / vy)
        b = float(x0 - k * y0)

        return (x1 + self.x1, y1 + self.y1,
                x2 + self.x1, y2 + self.y1), k, b, pts_full, scan_ys_full

    def detect_line_accurate(self, mask_rows, frame_id=None):
        h, w = mask_rows.shape
        ys = self.scan_ys
        pts_list = []

        roi_h = self.y2 - self.y1
        for i in range(h):
            row = mask_rows[i]
            # адаптивный порог ширины: дальние строки (верх) — уже, ближние (низ) — шире
            alpha     = ys[i] / (roi_h - 1 + 1e-5)
            min_width = int(MIN_RUN_WIDTH_FAR + alpha * (MIN_RUN_WIDTH_NEAR - MIN_RUN_WIDTH_FAR))
            # берём самый длинный непрерывный сегмент
            padded = np.concatenate(([0], (row > 0).astype(np.int8), [0]))
            diffs = np.diff(padded)
            starts = np.where(diffs == 1)[0]
            ends   = np.where(diffs == -1)[0]
            if len(starts) == 0:
                continue
            lengths = ends - starts
            best = np.argmax(lengths)
            if lengths[best] < min_width:
                continue
            x = (starts[best] + ends[best]) // 2
            pts_list.append((int(x), int(ys[i])))

        pts_full     = [(x + self.x1, y + self.y1) for x, y in pts_list]
        scan_ys_full = [int(y + self.y1) for y in ys]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        # MAD-фильтр: удаляем выбросы по отклонению от медианы
        xs_arr   = np.array([p[0] for p in pts_list], dtype=np.float32)
        median_x = np.median(xs_arr)
        mad      = np.median(np.abs(xs_arr - median_x))
        if mad > 1e-5:
            keep     = np.abs(xs_arr - median_x) <= 2.5 * mad
            pts_list = [p for p, k in zip(pts_list, keep) if k]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        pts = np.array(pts_list, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
        vx, vy, x0, y0 = vx[0], vy[0], x0[0], y0[0]

        if abs(vy) < 1e-5:
            return None, None, None, pts_full, scan_ys_full

        y1 = int(roi_h * LINE_Y_BOTTOM)
        y2 = int(roi_h * LINE_Y_TOP)
        x1 = int((y1 - y0) * vx / vy + x0)
        x2 = int((y2 - y0) * vx / vy + x0)

        k = float(vx / vy)
        b = float(x0 - k * y0)

        return (x1 + self.x1, y1 + self.y1,
                x2 + self.x1, y2 + self.y1), k, b, pts_full, scan_ys_full

    def detect_line_accurate_no_mad(self, mask_rows, frame_id=None):
        h, w = mask_rows.shape
        ys = self.scan_ys
        pts_list = []

        roi_h = self.y2 - self.y1
        for i in range(h):
            row = mask_rows[i]
            # адаптивный порог ширины: дальние строки (верх) — уже, ближние (низ) — шире
            alpha     = ys[i] / (roi_h - 1 + 1e-5)
            min_width = int(MIN_RUN_WIDTH_FAR + alpha * (MIN_RUN_WIDTH_NEAR - MIN_RUN_WIDTH_FAR))
            # берём самый длинный непрерывный сегмент
            padded = np.concatenate(([0], (row > 0).astype(np.int8), [0]))
            diffs = np.diff(padded)
            starts = np.where(diffs == 1)[0]
            ends   = np.where(diffs == -1)[0]
            if len(starts) == 0:
                continue
            lengths = ends - starts
            best = np.argmax(lengths)
            if lengths[best] < min_width:
                continue
            x = (starts[best] + ends[best]) // 2
            pts_list.append((int(x), int(ys[i])))

        pts_full     = [(x + self.x1, y + self.y1) for x, y in pts_list]
        scan_ys_full = [int(y + self.y1) for y in ys]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        # # MAD outlier filter: remove rows whose x deviates too far from the median
        # xs_arr   = np.array([p[0] for p in pts_list], dtype=np.float32)
        # median_x = np.median(xs_arr)
        # mad      = np.median(np.abs(xs_arr - median_x))
        # if mad > 1e-5:
        #     keep     = np.abs(xs_arr - median_x) <= 2.5 * mad
        #     pts_list = [p for p, k in zip(pts_list, keep) if k]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        pts = np.array(pts_list, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
        vx, vy, x0, y0 = vx[0], vy[0], x0[0], y0[0]

        if abs(vy) < 1e-5:
            return None, None, None, pts_full, scan_ys_full

        y1 = int(roi_h * LINE_Y_BOTTOM)
        y2 = int(roi_h * LINE_Y_TOP)
        x1 = int((y1 - y0) * vx / vy + x0)
        x2 = int((y2 - y0) * vx / vy + x0)

        k = float(vx / vy)
        b = float(x0 - k * y0)

        return (x1 + self.x1, y1 + self.y1,
                x2 + self.x1, y2 + self.y1), k, b, pts_full, scan_ys_full

    def detect_line_accurate_no_perspective(self, mask_rows, frame_id=None):
        h, w = mask_rows.shape
        ys = self.scan_ys
        pts_list = []

        for i in range(h):
            row = mask_rows[i]
            padded = np.concatenate(([0], (row > 0).astype(np.int8), [0]))
            diffs = np.diff(padded)
            starts = np.where(diffs == 1)[0]
            ends   = np.where(diffs == -1)[0]
            if len(starts) == 0:
                continue
            lengths = ends - starts
            best = np.argmax(lengths)
            if lengths[best] < MIN_RUN_WIDTH:
                continue
            x = (starts[best] + ends[best]) // 2
            pts_list.append((int(x), int(ys[i])))

        pts_full     = [(x + self.x1, y + self.y1) for x, y in pts_list]
        scan_ys_full = [int(y + self.y1) for y in ys]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        xs_arr   = np.array([p[0] for p in pts_list], dtype=np.float32)
        median_x = np.median(xs_arr)
        mad      = np.median(np.abs(xs_arr - median_x))
        if mad > 1e-5:
            keep     = np.abs(xs_arr - median_x) <= 2.5 * mad
            pts_list = [p for p, k in zip(pts_list, keep) if k]

        if len(pts_list) < 2:
            return None, None, None, pts_full, scan_ys_full

        pts = np.array(pts_list, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
        vx, vy, x0, y0 = vx[0], vy[0], x0[0], y0[0]

        if abs(vy) < 1e-5:
            return None, None, None, pts_full, scan_ys_full

        roi_h = self.y2 - self.y1
        y1 = int(roi_h * LINE_Y_BOTTOM)
        y2 = int(roi_h * LINE_Y_TOP)
        x1 = int((y1 - y0) * vx / vy + x0)
        x2 = int((y2 - y0) * vx / vy + x0)

        k = float(vx / vy)
        b = float(x0 - k * y0)

        return (x1 + self.x1, y1 + self.y1,
                x2 + self.x1, y2 + self.y1), k, b, pts_full, scan_ys_full

    def x_at_y(self, model, y):
        if not model["valid"]:
            return None
        return model["k"] * y + model["b"]

    def draw(self, image, model, color=(0, 255, 0), lane_center=0, center_x=0, thickness=2):
        if not model["valid"]:
            return image
        x1, y1, x2, y2 = model["line"]
        if lane_center != 0 and center_x != 0:
            cv2.line(image, (lane_center, 0), (lane_center, 400), (255, 0, 255), thickness)
            cv2.line(image, (center_x, 0), (center_x, 400), (0, 0, 255), thickness)
        return cv2.line(image, (x1, y1), (x2, y2), color, thickness)