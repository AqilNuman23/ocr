"""Report COCO average precision per label for a trained detector."""
import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from detection.dataset import make_loader
from region_detector import load_checkpoint


@torch.inference_mode()
def evaluate(model, loader, device):
    """Return {"map": ..., "ap50": ..., "per_label": {label: (AP, AP50)}}."""
    model.eval()
    dataset = loader.dataset
    category_ids = {index: cid for cid, index in dataset.index_by_category.items()}
    detections = []
    for images, targets in loader:
        outputs = model([image.to(device) for image in images])
        for target, output in zip(targets, outputs):
            for box, label, score in zip(output["boxes"].tolist(), output["labels"].tolist(),
                                         output["scores"].tolist()):
                if label in category_ids:
                    x1, y1, x2, y2 = box
                    detections.append({"image_id": target["image_id"], "category_id": category_ids[label],
                                       "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
    if not detections:
        return {"map": 0.0, "ap50": 0.0, "per_label": {}}

    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO(str(dataset.annotation_path))
        result = COCOeval(truth, truth.loadRes(detections), "bbox")
        result.evaluate()
        result.accumulate()
        result.summarize()
    per_label = {}
    # precision axes: IoU threshold, recall, category, area range, max detections
    for position, category_id in enumerate(result.params.catIds):
        precision = result.eval["precision"][:, :, position, 0, -1]
        if (precision > -1).any():
            per_label[truth.cats[category_id]["name"]] = (
                float(np.mean(precision[precision > -1])), float(np.mean(precision[0][precision[0] > -1])))
    return {"map": float(result.stats[0]), "ap50": float(result.stats[1]), "per_label": per_label}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training/data/synthetic"))
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--model", type=Path, default=Path("models/detector.pt"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(args.model, device)
    loader = make_loader(args.data, args.split, checkpoint["labels"], batch_size=4)
    metrics = evaluate(model, loader, device)
    print(f"Model trained on: {checkpoint['training_data']}; evaluated on: "
          f"{loader.dataset.description} {args.split} ({len(loader.dataset)} images)")
    print(f"{'label':<18}{'AP50-95':>9}{'AP50':>9}")
    for label, (ap, ap50) in metrics["per_label"].items():
        print(f"{label:<18}{ap:>9.3f}{ap50:>9.3f}")
    print(f"{'ALL':<18}{metrics['map']:>9.3f}{metrics['ap50']:>9.3f}")


if __name__ == "__main__":
    main()
