import argparse
from pathlib import Path

import cv2
import ijson
import numpy as np

from .download import download

SIZE = (384, 216)


def curve(poly, size=SIZE):
    points = np.array(poly["vertices"], dtype=float)
    result = [points[0]]
    i = 1
    while i < len(points):
        if poly["types"][i:i+3] == "CCC":
            a, b, c, d = points[i-1:i+3]
            for t in np.linspace(0, 1, 21)[1:]:
                u = 1 - t
                result.append(u**3*a + 3*u*u*t*b + 3*u*t*t*c + t**3*d)
            i += 3
        else:
            result.append(points[i])
            i += 1
    return np.rint(np.array(result) * np.array(size) / (1280, 720)).astype(np.int32)


def masks(labels, size=SIZE):
    road, lane = np.zeros((2, size[1], size[0]), np.uint8)
    for label in labels:
        attrs = label["attributes"]
        for poly in label.get("poly2d", []):
            if label["category"] == "drivable area":
                cv2.fillPoly(road, [curve(poly, size)], 1)
            elif (label["category"] == "lane" and attrs["laneDirection"] == "parallel"
                  and attrs["laneType"].endswith(("white", "yellow"))):
                cv2.polylines(lane, [curve(poly, size)], False, 1, round(2*size[0]/SIZE[0]))
    return road, lane


def prepare(root, split, count):
    files = sorted((root / "raw" / split).glob("*.jpg"))[:count]
    if len(files) != count:
        raise ValueError(f"Expected {count} {split} images, found {len(files)}")
    wanted = {f.name: f for f in files}
    out = root / split
    out.mkdir(exist_ok=True)
    manifest = []
    with (root / "raw" / (split + ".json")).open("rb") as stream:
        for sample in ijson.items(stream, "item", use_float=True):
            file = wanted.pop(sample["name"], None)
            if file is None:
                continue
            image = cv2.imread(str(file))
            if image is None or image.shape[:2] != (720, 1280):
                raise ValueError(f"Invalid image {file}")
            image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
            road, lane = masks(sample["labels"])
            np.save(out / (file.stem + ".npy"), np.dstack((image, road, lane)))
            manifest.append(file.stem)
            if not wanted:
                break
    if not manifest:
        raise ValueError("No matching annotations")
    (out / "ids.txt").write_text("\n".join(sorted(manifest)) + "\n")
    print(f"{split}: {len(manifest)} pairs, {len(wanted)} unlabelled skipped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=1600)
    parser.add_argument("--val", type=int, default=200)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if min(args.train, args.val) < 1:
        parser.error("train and val counts must be positive")
    root = Path("data")
    if not args.offline:
        download(root / "raw", args.train, args.val)
    for split in ("val", "train"):
        prepare(root, split, getattr(args, split))
