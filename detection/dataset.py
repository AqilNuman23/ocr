"""COCO dataset loading shared by training and evaluation."""
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader, Dataset

from region_detector import image_to_tensor


class RegionDataset(Dataset):
    def __init__(self, data_dir, split, labels, augment=False):
        self.annotation_path = Path(data_dir) / f"{split}.json"
        if not self.annotation_path.exists():
            raise SystemExit(f"{self.annotation_path} not found; run python -m detection.prepare first.")
        coco = json.loads(self.annotation_path.read_text(encoding="utf-8"))
        self.image_dir = Path(data_dir) / "images"
        self.description = coco.get("info", {}).get("description") or "unspecified"
        self.images = coco["images"]
        self.augment = augment
        # Exports may order categories differently, so map ids by name.
        self.index_by_category = {c["id"]: labels.index(c["name"]) + 1 for c in coco["categories"]}
        self.annotations = defaultdict(list)
        for annotation in coco["annotations"]:
            self.annotations[annotation["image_id"]].append(annotation)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, position):
        record = self.images[position]
        path = self.image_dir / record["file_name"]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Unreadable training image: {path}")
        # No flips: mirrored text and card layouts never occur in practice.
        if self.augment:
            image = cv2.convertScaleAbs(image, alpha=random.uniform(.8, 1.2), beta=random.uniform(-15, 15))
        boxes, labels = [], []
        for annotation in self.annotations[record["id"]]:
            x, y, w, h = annotation["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(self.index_by_category[annotation["category_id"]])
        return image_to_tensor(image), {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": record["id"],
        }


def collate(batch):
    return tuple(zip(*batch))


def make_loader(data_dir, split, labels, batch_size, augment=False, workers=2):
    return DataLoader(
        RegionDataset(data_dir, split, labels, augment), batch_size=batch_size, shuffle=augment,
        num_workers=workers, collate_fn=collate, persistent_workers=workers > 0,
    )
