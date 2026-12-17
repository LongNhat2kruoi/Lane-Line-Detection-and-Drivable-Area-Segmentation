import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from .transfer import restore

from .model import RoadNet, inputs, loss, scores


def load(split):
    folder = Path("data") / split
    ids = (folder / "ids.txt").read_text().splitlines()
    first = np.load(folder / (ids[0] + ".npy"))
    data = np.empty((len(ids), *first.shape), np.uint8)
    for row, name in zip(data, ids):
        row[:] = np.load(folder / (name + ".npy"))
    print(split, len(data), "samples", flush=True)
    return torch.from_numpy(data)


@torch.inference_mode()
def evaluate(model, data, batch, device, images=None):
    model.eval()
    counts = torch.zeros(3, 2, device=device, dtype=torch.long)
    for i, rows in enumerate(data.split(batch)):
        rows = rows.to(device)
        frames = rows[..., :3] if images is None else images[i*batch:(i+1)*batch].to(device)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(inputs(frames))
            pred = F.interpolate(logits.float(), size=rows.shape[1:3], mode="bilinear",
                                 align_corners=False) >= 0
        truth = rows[..., 3:].permute(0, 3, 1, 2).bool()
        for acc, mask in zip(counts, (pred & truth, pred, truth)):
            acc += mask.sum((0, 2, 3))
    return scores(counts).flatten().tolist()


def validation_images(model):
    if not hasattr(model, "size"):
        return None
    ids = Path("data/hd/val.txt").read_text().splitlines()
    order = {name: i for i, name in enumerate(ids)}
    names = Path("data/val/ids.txt").read_text().splitlines()
    hd = np.load("data/hd/val.npy", mmap_mode="r")
    return torch.from_numpy(hd[[order[n] for n in names], ..., :3])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--eval", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("epochs and batch must be positive")
    if not args.eval and any((args.out / n).exists() for n in ("metrics.csv", "best.pt", "last.pt")):
        parser.error("Run already exists. Choose a new --out directory.")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    print(torch.cuda.get_device_name() if amp else "CPU", flush=True)
    model = RoadNet().to(device, memory_format=torch.channels_last)
    val = load("val")
    fields = ["road_iou", "road_f1", "lane_iou", "lane_f1"]
    if args.eval:
        model = restore(args.eval, device)
        print(dict(zip(fields, evaluate(model, val, args.batch, device, validation_images(model)))))
        return
    train = load("train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0001)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    args.out.mkdir(parents=True, exist_ok=True)
    best = -1
    with (args.out / "metrics.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "seconds", "loss", *fields])
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            model.train()
            total = torch.zeros((), device=device)
            for indices in torch.randperm(len(train)).split(args.batch):
                rows = train[indices].to(device)
                if torch.rand(()) < 0.5:
                    rows = rows.flip(2)
                x = inputs(rows[..., :3])
                x = (x + torch.rand(len(rows), 1, 1, 1, device=device)*0.3 - 0.15).clamp(-1, 1)
                target = rows[..., 3:].permute(0, 3, 1, 2).float()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=amp):
                    output = model(x)
                error = loss(output, target)
                scaler.scale(error).backward()
                scaler.step(optimizer)
                scaler.update()
                total += error.detach() * len(rows)
            scheduler.step()
            metrics = evaluate(model, val, args.batch, device)
            row = [epoch, round(time.perf_counter()-start, 2), total.item()/len(train), *metrics]
            writer.writerow(row)
            log.flush()
            print(epoch, *(round(v, 4) for v in row[1:]), flush=True)
            score = (metrics[0] + metrics[2])/2
            if score > best:
                best = score
                torch.save(model.state_dict(), args.out / "best.pt")
            torch.save(model.state_dict(), args.out / "last.pt")
    if amp:
        print("Peak allocated MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
