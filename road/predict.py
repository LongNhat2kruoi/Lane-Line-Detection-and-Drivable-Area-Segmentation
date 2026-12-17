import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from .geometry import SOURCE, transform, estimate, LaneTracker
from .model import inputs
from .transfer import restore
from .prepare import SIZE


class Predictor:
    def __init__(self, checkpoint, threshold=0.5, source=SOURCE, lane_width=3.7, depth=30.0):
        if not 0 < threshold < 1 or min(lane_width, depth) <= 0:
            raise ValueError("Invalid threshold or BEV scale")
        points = np.float32(source)
        if (points.shape != (4, 2) or not ((points >= 0) & (points <= 1)).all()
                or not cv2.isContourConvex(points)):
            raise ValueError("Expected a convex quadrilateral in normalized coordinates")
        self.source, self.lane_width, self.depth = points, lane_width, depth
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = restore(checkpoint, self.device)
        self.size = getattr(self.model, "size", SIZE)
        self.threshold = threshold
        self.previous = None
        self.tracker = LaneTracker()

    @torch.inference_mode()
    def __call__(self, frame, *, draw_label=True):
        h, w = frame.shape[:2]
        image = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        x = inputs(torch.from_numpy(image[None]).to(self.device))
        prob = self.model(x)[0].sigmoid().cpu().numpy()
        road, lane = prob[0] >= 0.5, prob[1] >= self.threshold
        self.coverage = float(road.mean() * 100)
        out = frame.copy()
        for mask, color, alpha in [(road, (95, 190, 34), .35), (lane, (0, 180, 255), .8)]:
            full = cv2.resize(mask.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST)
            tinted = cv2.addWeighted(frame, 1-alpha, np.full_like(frame, color), alpha, 0)
            cv2.copyTo(tinted, full, out)
        bev, matrix = transform(lane.astype("uint8"), self.source)
        if self.previous is None:
            self.tracker = LaneTracker()
        fit = estimate(bev, self.lane_width, self.depth, self.tracker)
        label = "Lane geometry unavailable"
        if fit is not None:
            left, right, radius, offset = fit
            self.previous = radius, offset
            distance = ">9999" if radius > 9999 else f"{radius:.0f}"
            label = f"Approx. radius {distance} m   Offset {offset:+.2f} m"
            for line in (left, right):
                pts = np.column_stack((line, np.arange(len(line)))).astype("f")
                src = cv2.perspectiveTransform(pts[:, None], np.linalg.inv(matrix))
                src *= (w/self.size[0], h/self.size[1])
                cv2.polylines(out, [src.astype("int32")], False, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            self.previous = None
        if not draw_label:
            return out
        scale = w/1600
        cv2.rectangle(out, (0, 0), (int(.65*w), int(55*scale)), (25, 25, 25), -1)
        cv2.putText(out, label, (int(12*scale), int(37*scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (245, 245, 245), max(1, round(scale*2)), cv2.LINE_AA)
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--weights", default="runs/baseline/best.pt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--camera", type=Path)
    args = parser.parse_args()
    camera = json.loads(args.camera.read_text()) if args.camera else {}
    predict = Predictor(args.weights, args.threshold, **camera)
    photo = args.source.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    output = args.output or Path("runs") / (args.source.stem + ("_result.jpg" if photo else "_result.mp4"))
    if output.resolve() == args.source.resolve():
        raise ValueError("Choose a distinct output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    if photo:
        frame = cv2.imread(str(args.source))
        if frame is None or not cv2.imwrite(str(output), predict(frame)):
            raise IOError("Could not read input or save prediction")
    else:
        cap = cv2.VideoCapture(str(args.source))
        writer = None
        count = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if writer is None:
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                             cap.get(cv2.CAP_PROP_FPS) or 25, frame.shape[1::-1])
                    if not writer.isOpened():
                        raise IOError("Cannot create MP4")
                    start = time.perf_counter()
                writer.write(predict(frame))
                count += 1
            if not count:
                raise IOError("No video frames decoded")
            print(f"{count} frames, {count/(time.perf_counter()-start):.1f} FPS including encoding")
        finally:
            cap.release()
            if writer is not None:
                writer.release()
    print(output)


if __name__ == "__main__":
    main()
