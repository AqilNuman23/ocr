"""Train the card/field detector locally with TorchVision Faster R-CNN."""
import argparse
import random
import time
from pathlib import Path

import torch

from detection.dataset import make_loader
from detection.evaluate import evaluate
from region_detector import ARCHITECTURES, LABELS, build_model, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training/data/synthetic"))
    parser.add_argument("--output", type=Path, default=Path("models/detector.pt"))
    parser.add_argument("--arch", choices=sorted(ARCHITECTURES), default="mobilenet")
    parser.add_argument("--init", type=Path, help="Fine-tune this checkpoint instead of COCO weights.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("No CUDA device available to PyTorch; training on CPU will be slow.")

    train_loader = make_loader(args.data, "train", LABELS, args.batch_size, True, args.workers)
    val_loader = make_loader(args.data, "val", LABELS, args.batch_size, False, args.workers)
    training_data = train_loader.dataset.description
    if args.init:
        model, previous = load_checkpoint(args.init, device)
        if previous["labels"] != LABELS:
            raise SystemExit(f"{args.init} was trained with different labels: {previous['labels']}")
        arch = previous["arch"]
        training_data = f"{previous['training_data']} + {training_data}"
    else:
        arch = args.arch
        model = build_model(arch, len(LABELS), pretrained=True).to(device)

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=.1)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, total = time.time(), 0.0
        for images, targets in train_loader:
            images = [image.to(device) for image in images]
            targets = [{k: t[k].to(device) for k in ("boxes", "labels")} for t in targets]
            with torch.autocast(device, enabled=device == "cuda"):
                loss = sum(model(images, targets).values())
            if not torch.isfinite(loss):
                raise SystemExit(f"Training diverged at epoch {epoch} (loss {loss.item()}); lower --lr.")
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
        metrics = evaluate(model, val_loader, device)
        saved = metrics["map"] > best
        if saved:
            best = metrics["map"]
            torch.save({
                "arch": arch,
                "labels": LABELS,
                "training_data": training_data,
                "val_map": best,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            }, args.output)
        print(f"epoch {epoch}/{args.epochs} loss={total / len(train_loader):.4f} "
              f"val_AP={metrics['map']:.3f} val_AP50={metrics['ap50']:.3f} "
              f"{time.time() - started:.0f}s{' saved' if saved else ''}", flush=True)
    print(f"Best validation AP {best:.3f}; model saved to {args.output}")


if __name__ == "__main__":
    main()
