"""Build a separate disk-backed dataset. Preserve the original validation masks."""
from pathlib import Path
import argparse

import cv2
import ijson
import numpy as np

from .prepare import masks
from .download import download

SIZE = (640, 360)
ROOT = Path("data/hd")


def build(split, paths):
    names = {p.name: p for p in paths}
    ids = []
    temp = ROOT / f"{split}.tmp"
    rows = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8,
                                     shape=(len(paths), SIZE[1], SIZE[0], 4))
    with Path(f"data/raw/{split}.json").open("rb") as src:
        for sample in ijson.items(src, "item", use_float=True):
            path = names.pop(sample["name"], None)
            if path is None:
                continue
            frame = cv2.imread(str(path))
            if frame is None or frame.shape[:2] != (720, 1280):
                raise ValueError(path)
            row = rows[len(ids)]
            row[..., :3] = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
            road, lane = masks(sample["labels"], SIZE)
            row[..., 3] = road | (lane << 1)
            del row
            ids.append(path.stem)
            if len(ids) % 500 == 0:
                print(split, len(ids), flush=True)
            if not names:
                break
    del rows
    if not ids or (split == "val" and names):
        raise ValueError("Missing labels")
    temp.replace(ROOT / f"{split}.npy")
    (ROOT / f"{split}.txt").write_text("\n".join(ids)+"\n")
    print(split, len(ids), "labelled,", len(names), "skipped", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--count", type=int, default=5050)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if not args.offline:
        download(Path("data/raw"), args.count, 200)
    train = sorted(Path("data/raw/train").glob("*.jpg"))[:args.count]
    val = [Path("data/raw/val") / (name+".jpg")
           for name in Path("data/val/ids.txt").read_text().splitlines()]
    if len(train) != args.count or {p.stem for p in train} & {p.stem for p in val}:
        raise ValueError("Insufficient images or train/val overlap")
    build("val", val)
    build("train", train)
