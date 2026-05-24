"""
Извлекает кадры из всех .bag файлов в data/bag/ и копирует их в data/.
Имя файла: {bag_stem}_camera_{idx:05d}.jpg — не пересекается с frame_XXX.jpg / imageX.png.
Повторный запуск пропускает уже существующие файлы.
"""

from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

BAG_DIR  = Path("data/bag")
DATA_DIR = Path("data")
TOPIC    = "/autobot06/camera_node/image/compressed"


def main() -> None:
    bags = sorted(BAG_DIR.glob("*.bag"))
    if not bags:
        print(f"Нет .bag файлов в {BAG_DIR}")
        return

    typestore = get_typestore(Stores.ROS1_NOETIC)

    total_saved = 0
    total_skipped = 0

    for bag_path in bags:
        print(f"\n{bag_path.name}")
        stem = bag_path.stem

        with AnyReader([bag_path], default_typestore=typestore) as reader:
            conns = [c for c in reader.connections if c.topic == TOPIC]
            if not conns:
                print(f"  топик {TOPIC!r} не найден — пропуск")
                continue

            print(f"  кадров в bag: {conns[0].msgcount}")
            saved = skipped = 0

            for idx, (conn, ts, raw) in enumerate(reader.messages(connections=conns)):
                out_path = DATA_DIR / f"{stem}_camera_{idx:05d}.jpg"

                if out_path.exists():
                    skipped += 1
                    continue

                msg = reader.deserialize(raw, conn.msgtype)
                arr = np.frombuffer(msg.data, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    print(f"  [WARN] не удалось декодировать кадр {idx}")
                    continue

                cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1

        print(f"  сохранено: {saved}  пропущено (уже есть): {skipped}")
        total_saved += saved
        total_skipped += skipped

    print(f"\nИтого сохранено: {total_saved}  пропущено: {total_skipped}")
    print("=== ГОТОВО ===")


if __name__ == "__main__":
    main()