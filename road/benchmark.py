"""Evaluate held-out scenes and a controlled reduction in marking contrast."""
import argparse
import csv
from pathlib import Path

import cv2
import ijson
import numpy as np
import torch

from .geometry import estimate, transform
from .model import inputs
from .transfer import restore
from .train import evaluate, load, validation_images


def fade(image, mask):
    # Estimate the background from nearby pixels and blend only at markings.
    background = cv2.inpaint(image.copy(), mask.copy(), 4, cv2.INPAINT_TELEA)
    return cv2.addWeighted(image, .4, background, .6, 0)


def scenes(names):
    wanted = set(names)
    result = {}
    with Path("data/raw/val.json").open("rb") as f:
        for sample in ijson.items(f, "item", use_float=True):
            name = Path(sample["name"]).stem
            if name in wanted:
                result[name] = sample["attributes"]["scene"]
                if len(result) == len(wanted):
                    break
    return np.array([result[n] for n in names])


@torch.inference_mode()
def geometry_count(model, data, batch, device):
    count = 0
    model.eval()
    for rows in data.split(batch):
        logits = model(inputs(rows[..., :3].to(device)))
        for lane in (logits[:, 1] >= 0).byte().cpu().numpy():
            count += estimate(transform(lane)[0]) is not None
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("runs/baseline/best.pt"))
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = restore(args.weights, device)
    val = load("val")
    images = validation_images(model)
    names = Path("data/val/ids.txt").read_text().splitlines()
    scene = scenes(names)
    target = args.weights.with_suffix(".benchmark.csv")
    with target.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "images", "road_iou", "road_f1", "lane_iou", "lane_f1"])

        def report(label, subset, frames):
            if len(subset):
                metrics = evaluate(model, subset, args.batch, device, frames)
                writer.writerow([label, len(subset), *metrics])
                print(label, len(subset), *(round(x, 4) for x in metrics))

        report("all", val, images)
        usable = geometry_count(model, val if images is None else images, args.batch, device)
        print(f"BEV estimates available on {usable}/{len(val)} images")
        for label in ("highway", "city street"):
            report(label, val[scene == label], None if images is None else images[scene == label])
        for i, row in enumerate(val.numpy()):
            if images is None:
                row[..., :3] = fade(row[..., :3], row[..., 4])
            else:
                frame = images[i].numpy()
                mask = cv2.resize(row[..., 4], frame.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                frame[:] = fade(frame, mask)
        report("synthetic fading", val, images)


if __name__ == "__main__":
    main()
