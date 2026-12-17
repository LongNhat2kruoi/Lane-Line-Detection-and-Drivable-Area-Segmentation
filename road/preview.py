"""Compare original, ground truth and predicted masks on held-out images."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from .predict import Predictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="runs/baseline/best.pt")
    parser.add_argument("--output", type=Path, default=Path("runs/preview.jpg"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    predictor = Predictor(args.weights)
    folder = Path("data/val")
    names = (folder / "ids.txt").read_text().splitlines()
    rows = []
    for name in np.random.default_rng(args.seed).choice(names, min(5, len(names)), replace=False):
        sample = np.load(folder / (name + ".npy"))
        original = sample[..., :3].copy()
        painted = original.copy()
        painted[sample[..., 3] > 0] = (95, 190, 34)
        truth = cv2.addWeighted(original, .65, painted, .35, 0)
        truth[sample[..., 4] > 0] = (0, 180, 255)
        predictor.previous = None
        full = cv2.imread(str(Path("data/raw/val") / (name+".jpg")))
        pred = predictor(full if full is not None else original)
        rows.append(np.hstack((original, truth, cv2.resize(pred, original.shape[1::-1]))))
    header = np.full((38, rows[0].shape[1], 3), 25, dtype=np.uint8)
    for i, title in enumerate(("Input", "BDD100K labels", "Prediction")):
        cv2.putText(header, title, (i*original.shape[1]+10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (245, 245, 245), 1, cv2.LINE_AA)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), np.vstack([header, *rows])):
        raise IOError("Cannot write preview")


if __name__ == "__main__":
    main()
