"""
Склеивает фото из выбранной папки в mp4-видео.
Директории выбираются интерактивно, как в терминале.
"""

import argparse
import sys
from pathlib import Path
import cv2

try:
    from tqdm import tqdm
    _has_tqdm = True
except ImportError:
    _has_tqdm = False

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_FPS = 30.0
FOURCC = cv2.VideoWriter_fourcc(*"mp4v")


# ── прогресс-бар ─────────────────────────────────────────────────────────────

def _progress(iterable, total: int, desc: str):
    if _has_tqdm:
        return tqdm(iterable, total=total, desc=desc, unit="кадр", ncols=70)
    return _SimpleProgress(iterable, total, desc)


class _SimpleProgress:
    def __init__(self, iterable, total: int, desc: str):
        self._it = iter(iterable)
        self.total = total
        self.desc = desc
        self.n = 0

    def __iter__(self):
        for item in self._it:
            yield item
            self.n += 1
            bar = "#" * int(self.n / self.total * 30)
            sys.stdout.write(f"\r{self.desc}: [{bar:<30}] {self.n}/{self.total}")
            sys.stdout.flush()
        sys.stdout.write("\n")


# ── навигация по директориям ──────────────────────────────────────────────────

def _image_count(d: Path) -> int:
    try:
        return sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in EXTENSIONS)
    except PermissionError:
        return 0


def _list_subdirs(current: Path) -> list[Path]:
    try:
        return sorted(
            d for d in current.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )
    except PermissionError:
        return []


def browse_dir(start: Path, title: str, require_images: bool = False) -> Path:
    """
    Интерактивный навигатор директорий.
      0       — перейти на уровень выше
      1..N    — войти в подпапку
      Enter   — выбрать текущую директорию
    """
    current = start.resolve()

    while True:
        subdirs = _list_subdirs(current)

        print(f"\n{'─' * 50}")
        print(f"  {title}")
        print(f"  Текущая: {current}")
        print(f"{'─' * 50}")
        print(f"   0.  .. (на уровень выше)")
        for i, d in enumerate(subdirs, 1):
            n = _image_count(d)
            tag = f"  [{n} кадров]" if n else ""
            print(f"  {i:>2}.  {d.name}/{tag}")

        here_n = _image_count(current)
        here_hint = f"  ({here_n} кадров)" if here_n else "  (нет кадров)"
        print(f"{'─' * 50}")
        ans = input(f"  [номер] перейти | Enter — выбрать текущую{here_hint}: ").strip()

        if ans == "":
            if require_images and here_n == 0:
                print("  В текущей папке нет изображений, выберите другую.")
                continue
            return current

        if ans == "0":
            parent = current.parent
            if parent == current:
                print("  Уже в корне файловой системы.")
            else:
                current = parent
            continue

        if ans.isdigit() and 1 <= int(ans) <= len(subdirs):
            current = subdirs[int(ans) - 1]
        else:
            print(f"  Неверный ввод — введите число от 0 до {len(subdirs)} или Enter.")


# ── сборка видео ──────────────────────────────────────────────────────────────

def build_video(src_dir: Path, output: Path, fps: float) -> None:
    frames = sorted(
        f for f in src_dir.iterdir()
        if f.is_file() and f.suffix.lower() in EXTENSIONS
    )
    if not frames:
        raise SystemExit(f"Нет изображений в {src_dir}")

    first = cv2.imread(str(frames[0]))
    if first is None:
        raise SystemExit(f"Не удалось прочитать {frames[0]}")

    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(output), FOURCC, fps, (w, h))

    skipped = 0
    for path in _progress(frames, len(frames), "Сборка видео"):
        img = cv2.imread(str(path))
        if img is None:
            print(f"  [SKIP] {path.name}")
            skipped += 1
            continue
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        writer.write(img)

    writer.release()
    print(f"\nВидео сохранено: {output}")
    print(f"  Кадров: {len(frames) - skipped}/{len(frames)},  {fps:.0f} fps,  {w}x{h}")


# ── точка входа ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Склеить фото в mp4")
    parser.add_argument("src", nargs="?", help="Папка с кадрами (пропустить — интерактивный выбор)")
    parser.add_argument("-o", "--output", help="Путь к выходному файлу")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help=f"FPS (по умолчанию: {DEFAULT_FPS})")
    args = parser.parse_args()

    cwd = Path(".").resolve()

    # выбор источника
    if args.src:
        src_dir = Path(args.src).resolve()
        if not src_dir.is_dir():
            raise SystemExit(f"Папка не найдена: {src_dir}")
    else:
        src_dir = browse_dir(cwd, "Выбор папки с кадрами", require_images=True)

    # выбор места сохранения
    if args.output:
        output = Path(args.output)
    else:
        save_dir = browse_dir(cwd, "Выбор папки для сохранения видео")
        default_name = f"{src_dir.name}.mp4"
        name = input(f"\n  Имя файла [{default_name}]: ").strip()
        output = save_dir / (name if name else default_name)

    build_video(src_dir, output, args.fps)


if __name__ == "__main__":
    main()
