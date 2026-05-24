# Детекция линий разметки — Duckietown

Оптимизация алгоритма детекции жёлтых и белых линий разметки для автономных роботов платформы [Duckietown](https://www.duckietown.org). Реализовано на Python с использованием OpenCV и NumPy.

**Результаты по сравнению с исходным алгоритмом:**
- Скорость: ускорение в 2–3 раза (построчная маска вместо полной ROI)
- Точность: снижение ошибки в 4 раза для жёлтых линий, в 2 раза для белых (FN+FP+INP: 86% → 20% и 31% → 17%)

---

## Установка

```bash
pip install opencv-python numpy scipy
# опционально — для bag_extract_to_data.py:
```

---

## Структура файлов

```
example.py                  — ядро: класс ImageLineProcessingOptimized
utils.py                    — общие утилиты и реестр методов

time-test-wrapper.py        — замер скорости (один метод, все фото из data/)
accuracy-test-wrapper.py    — оценка точности по разметке LabelMe (все методы)

debug_photos_to_video.py    — сборка debug-фото в mp4-видео
bag_extract_to_data.py      — извлечение кадров из ROS .bag файлов

data/                       — изображения для тестирования
data/marked/                — изображения + JSON-разметка LabelMe
data/bag/                   — .bag файлы (опционально)
debug_photos/               — debug-визуализация
results/                    — CSV с результатами
```

---

## Использование

### Замер скорости

```bash
python time-test-wrapper.py
```

Интерактивно спрашивает метод обработки, режим debug, баланс белого, HSV-маску. Прогоняет выбранный метод по всем изображениям из `data/`, выводит тайминги каждого этапа (roi, hsv, mask, detect) и сохраняет статистику в `results/time.csv`.

### Оценка точности

```bash
python accuracy-test-wrapper.py
```

Требует наличия изображений и JSON-разметки LabelMe в `data/marked/`. Прогоняет все методы детекции, сравнивает результат с эталонной разметкой, вычисляет метрики FN/FP/INP и x_error на высотах 50/60/70/80% кадра. Сохраняет:
- `results/accuracy.csv` — подробно по каждому кадру и методу
- `results/evaluation_summary.csv` — сводная таблица

### Сборка видео из debug-фото

```bash
python debug_photos_to_video.py
# или с указанием папки напрямую:
python debug_photos_to_video.py debug_photos/evaluate/detect_line_accurate -o output.mp4 --fps 30
```

### Извлечение кадров из .bag файлов

```bash
python bag_extract_to_data.py
```

Читает все `.bag` файлы из `data/bag/`, извлекает кадры с топика `/autobot06/camera_node/image/compressed`, сохраняет в `data/` с именами `{bag_stem}_camera_{idx:05d}.jpg`. Повторный запуск пропускает уже существующие файлы.

---

## Методы детекции

Реестр методов определён в `utils.py`. Все методы реализованы в классе `ImageLineProcessingOptimized` (`example.py`).

| # | Метод | Описание |
|---|-------|----------|
| 1 | `detect_line_fast` | Полная ROI-маска, аппроксимация cv2.fitLine L2 |
| 2 | `detect_line_fast_updated` | Построчная маска, cv2.fitLine L2 — **основной быстрый метод** |
| 3 | `detect_line_fast_updated_polyfit` | Построчная маска, np.polyfit |
| 4 | `detect_line_fast_updated_linregress` | Построчная маска, scipy.linregress |
| 5 | `detect_line_fast_updated_lstsq` | Построчная маска, ручной МНК |
| 6 | `detect_line_fast_updated_huber` | Построчная маска, cv2.fitLine Huber |
| 7 | `detect_line_accurate` | Широкий прогон + MAD-фильтр + Huber — **основной точный метод** |
| 8 | `detect_line_accurate_no_mad` | Широкий прогон + Huber, без MAD-фильтра |
| 9 | `detect_line_accurate_no_perspective` | Широкий прогон + MAD, фиксированный порог ширины |

Чтобы добавить новый метод: реализовать его в `example.py` с сигнатурой `detect_*(self, mask_rows, frame_id=None)`, вернуть `(line, k, b, pts_full, scan_ys_full)`, добавить строку в `METHODS` в `utils.py`.

---

## Алгоритм

Класс `ImageLineProcessingOptimized` (`example.py`) принимает изображение и возвращает параметры прямой в формате `x = k*y + b`.

**Общая схема:**
1. Выделение ROI (нижняя часть кадра, задаётся константами `ROI_Y_START`/`ROI_Y_END`)
2. Цветовая фильтрация — BGR или HSV (флаг `use_hsv`)
3. Сканирование 11 горизонтальных строк внутри ROI
4. Для каждой строки — нахождение центра линии
5. Аппроксимация набора точек прямой
6. Возврат координат, k, b и отладочных данных

**Цветовые диапазоны** хранятся в `__init__` как `lower_hsv/upper_hsv` (для HSV) и `lower_bgr/upper_bgr` (для BGR). Выбор диапазона зависит от флага `use_hsv` в методе `process()`.

**Параметры** (верхний уровень `example.py`):

| Константа | Значение | Описание |
|-----------|----------|----------|
| `ROI_Y_START` | 0.45 | Верхняя граница ROI (доля высоты) |
| `ROI_Y_END` | 0.95 | Нижняя граница ROI |
| `ROWS_NUMBER` | 11 | Количество строк сканирования |
| `MIN_RUN_WIDTH_FAR` | 3 | Мин. ширина сегмента вверху ROI |
| `MIN_RUN_WIDTH_NEAR` | 20 | Мин. ширина сегмента внизу ROI |

---

## Метрика точности

Используется в `accuracy-test-wrapper.py`. Эталон — ручная разметка LabelMe (JSON с двумя точками линии на изображение).

```
x_error = |x_detected - x_gt| / image_width * 100%
```

Вычисляется на высотах 50, 60, 70, 80% кадра. Линия считается корректной, если сумма `x_error` по четырём высотам не превышает 50% ширины изображения.

**Типы ошибок:**
- **FN** (False Negative) — линия есть в разметке, детектор не нашёл
- **FP** (False Positive) — разметки нет, детектор сработал
- **INP** (Incorrect Prediction) — линия найдена, но с превышением порога ошибки

---

## Формат разметки LabelMe

JSON-файл должен лежать рядом с изображением в `data/marked/` с тем же именем.

```json
{
  "shapes": [
    {"label": "yellow", "points": [[x1, y1], [x2, y2]]},
    {"label": "white",  "points": [[x1, y1], [x2, y2]]}
  ]
}
```

Допустимые метки: `yellow` / `y` для жёлтой линии, `white` / `w` для белой.
