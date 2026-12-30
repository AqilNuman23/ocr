"""Validate a COCO detection dataset and split it without document leakage.

Expects DATA/annotations.json and DATA/images/ and writes DATA/{train,val,test}.json.
Name photos of the same document or person "<group>__<anything>.jpg"; every image
in a group stays in one split. Files without "__" form their own group.
"""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from region_detector import LABELS

SPLITS = ("train", "val", "test")


def group_key(file_name):
    return Path(file_name).stem.split("__")[0]


def validate(coco, image_dir):
    """Return a list of problems; empty means the dataset is usable."""
    problems = []
    names = {c["id"]: c["name"] for c in coco["categories"]}
    unknown = sorted(set(names.values()) - set(LABELS))
    if unknown:
        problems.append(f"unknown labels {unknown}; allowed: {LABELS}")
    images = {image["id"]: image for image in coco["images"]}
    if len(images) != len(coco["images"]):
        problems.append("duplicate image ids")

    groups_by_hash = {}
    for image in images.values():
        path = image_dir / image["file_name"]
        if not path.is_file():
            problems.append(f"{image['file_name']}: missing file")
            continue
        # Same decoding as the API, so EXIF-rotated photos are caught here.
        pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if pixels is None:
            problems.append(f"{image['file_name']}: unreadable image")
        elif pixels.shape[:2] != (image["height"], image["width"]):
            problems.append(f"{image['file_name']}: annotated as {image['width']}x{image['height']} but decodes "
                            f"to {pixels.shape[1]}x{pixels.shape[0]} (EXIF rotation?)")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        group = group_key(image["file_name"])
        if groups_by_hash.setdefault(digest, group) != group:
            problems.append(f"{image['file_name']}: identical to an image in group {groups_by_hash[digest]!r}")

    for annotation in coco["annotations"]:
        image = images.get(annotation["image_id"])
        if image is None or annotation["category_id"] not in names:
            problems.append(f"annotation {annotation['id']}: unknown image or category")
            continue
        x, y, w, h = annotation["bbox"]
        if w < 1 or h < 1 or x < -1 or y < -1 or x + w > image["width"] + 1 or y + h > image["height"] + 1:
            problems.append(f"{image['file_name']}: bad {names[annotation['category_id']]} box {annotation['bbox']}")
    return problems


def split_groups(coco, val_fraction, test_fraction, seed):
    groups = defaultdict(list)
    for image in coco["images"]:
        groups[group_key(image["file_name"])].append(image)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    val_count = max(1, round(len(keys) * val_fraction))
    test_count = max(1, round(len(keys) * test_fraction))
    if len(keys) <= val_count + test_count:
        raise ValueError(f"Only {len(keys)} document groups; too few to split into train, val and test.")
    chosen = {
        "val": keys[:val_count],
        "test": keys[val_count:val_count + test_count],
        "train": keys[val_count + test_count:],
    }
    result = {}
    for split, split_keys in chosen.items():
        images = [image for key in split_keys for image in groups[key]]
        ids = {image["id"] for image in images}
        result[split] = {
            "info": coco.get("info", {}),
            "images": images,
            "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
            "categories": coco["categories"],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training/data/synthetic"))
    parser.add_argument("--val", type=float, default=.15)
    parser.add_argument("--test", type=float, default=.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    coco = json.loads((args.data / "annotations.json").read_text(encoding="utf-8"))
    problems = validate(coco, args.data / "images")
    if problems:
        shown = "\n  ".join(problems[:20])
        raise SystemExit(f"{len(problems)} dataset problem(s):\n  {shown}")

    names = {c["id"]: c["name"] for c in coco["categories"]}
    for split, part in split_groups(coco, args.val, args.test, args.seed).items():
        (args.data / f"{split}.json").write_text(json.dumps(part), encoding="utf-8")
        counts = Counter(names[a["category_id"]] for a in part["annotations"])
        print(f"{split}: {len(part['images'])} images, " + ", ".join(f"{n}={counts[n]}" for n in LABELS))
        missing = [n for n in LABELS if not counts[n]]
        if missing:
            print(f"  warning: no {missing} examples in {split}")


if __name__ == "__main__":
    main()
