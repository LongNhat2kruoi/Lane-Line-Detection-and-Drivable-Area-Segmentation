"""Fine-tune ResNet34 on the memory-mapped 640x360 split."""
import argparse
import csv
from pathlib import Path
import time
import numpy as np
import torch

from .model import loss
from .train import evaluate, load, validation_images
from .transfer import ResUNet, augment


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--delta", type=float, default=.002)
    parser.add_argument("--out", type=Path, default=Path("runs/experiment02"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.patience) < 1 or args.delta < 0:
        parser.error("Invalid training parameters")
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    state_path = root / "resume.pt"
    if not args.resume and any(root.iterdir()):
        parser.error("Use a fresh directory or --resume")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model = ResUNet(pretrained=not args.resume).to(device, memory_format=torch.channels_last)
    frozen = model.encoder[:3]
    frozen.requires_grad_(False)
    opt = torch.optim.AdamW([
        {"params": model.encoder[3:].parameters(), "lr": .0001},
        {"params": list(model.decoder.parameters()) + list(model.head.parameters()), "lr": .001}
    ], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=.4, patience=2, threshold=args.delta, threshold_mode="abs")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history, best, anchor, stale = [], -1., -1., 0
    if args.resume:
        state = torch.load(state_path, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best, anchor, stale = state["progress"]
        torch.set_rng_state(state["rng"])
        if amp and state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"])
        del state
    train = np.load("data/hd/train.npy", mmap_mode="r")
    buffer = np.empty((args.batch, *train.shape[1:]), dtype=np.uint8)
    n = len(Path("data/hd/train.txt").read_text().splitlines())
    val = load("val")
    images = validation_images(model)
    print(device, n, "training samples", args, flush=True)
    for epoch in range(len(history)+1, args.epochs+1):
        if stale >= args.patience:
            break
        started = time.perf_counter()
        model.train()
        frozen.eval()
        total = torch.zeros((), device=device)
        for j, indices in enumerate(torch.randperm(n).split(args.batch)):
            for dest, idx in zip(buffer, indices.tolist()):
                np.copyto(dest, train[idx])
            rows = torch.from_numpy(buffer[:len(indices)]).to(device)
            x, target = augment(rows)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                logits = model(x)
            error = loss(logits, target)
            scaler.scale(error).backward()
            scaler.step(opt)
            scaler.update()
            total += error.detach()*len(indices)
            if j == 0 or (j+1) % 100 == 0:
                print(epoch, "batch", j+1, "loss", round(error.item(), 4),
                      "elapsed", round(time.perf_counter()-started, 1), flush=True)
        metrics = evaluate(model, val, args.batch, device, images)
        score = (metrics[0]+metrics[2])/2
        if not np.isfinite(total.item()):
            raise FloatingPointError("Non-finite loss")
        history.append([epoch, round(time.perf_counter()-started, 2), total.item()/n,
                        *metrics, opt.param_groups[1]["lr"]])
        print("epoch", history[-1], flush=True)
        scheduler.step(score)
        if score > best:
            best = score
            save(model.state_dict(), root / "best.pt")
        if score > anchor + args.delta:
            stale, anchor = 0, score
        else:
            stale += 1
        save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                  scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                  rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if amp else None,
                  progress=(history, best, anchor, stale)), state_path)
        with (root / "metrics.tmp").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow("epoch seconds loss road_iou road_f1 lane_iou lane_f1 decoder_lr".split())
            writer.writerows(history)
        (root / "metrics.tmp").replace(root / "metrics.csv")
    save(model.state_dict(), root / "last.pt")
    print("Finished", len(history), "epochs, best mean IoU", best, flush=True)


if __name__ == "__main__":
    main()
