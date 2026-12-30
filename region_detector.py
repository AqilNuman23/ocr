"""Optional card/field detector that feeds cropped regions to EasyOCR.

The API works without a trained model: RegionDetector.available is then False.
Training lives in the detection/ package; see detection/README.md.
"""
import os
import re
from pathlib import Path

import cv2
import torch
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn_v2,
)

MODEL_PATH = Path(os.environ.get(
    "OCR_DETECTOR_MODEL",
    Path(__file__).resolve().parent / "models" / "detector.pt",
))

# Class index 0 is reserved for background, so labels start at index 1.
LABELS = [
    "mykad",
    "driving_license",
    "portrait",
    "id_number",
    "name",
    "address",
    "license_class",
    "validity",
    "chip",
    "flag",
    "card_title",
    "logo",
    "ghost_portrait",
    "citizenship",
    "religion",
    "gender",
]
CARD_LABELS = ("mykad", "driving_license")
TEXT_LABELS = ("id_number", "name", "address", "license_class", "validity",
               "citizenship", "religion", "gender")

ARCHITECTURES = {
    "mobilenet": fasterrcnn_mobilenet_v3_large_fpn,
    "resnet50": fasterrcnn_resnet50_fpn_v2,
}

# Text is upscaled to at least this crop height per expected line before OCR.
MIN_CROP_HEIGHT = {"address": 160}
DEFAULT_MIN_CROP_HEIGHT = 64
CROP_ALLOWLIST = {"id_number": "0123456789-", "validity": "0123456789/- "}


def build_model(arch, num_labels, pretrained=False):
    """Build a detector; pretrained=True downloads COCO weights for training."""
    factory = ARCHITECTURES[arch]
    if not pretrained:
        return factory(weights=None, weights_backbone=None, num_classes=num_labels + 1)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model = factory(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_labels + 1)
    return model


def load_checkpoint(path, device="cpu"):
    # weights_only prevents a checkpoint from executing arbitrary pickled code.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["arch"], len(checkpoint["labels"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def image_to_tensor(image_bgr):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


def join_ocr_lines(results):
    """Order EasyOCR blocks top-to-bottom, then left-to-right within a line."""
    blocks = []
    for bbox, text, _ in results:
        ys = [point[1] for point in bbox]
        blocks.append((sum(ys) / len(ys), max(ys) - min(ys), min(p[0] for p in bbox), text.strip()))
    lines = []
    for block in sorted(blocks):
        if lines and block[0] - lines[-1][0][0] < 0.5 * max(block[1], lines[-1][0][1]):
            lines[-1].append(block)
        else:
            lines.append([block])
    return [" ".join(b[3] for b in sorted(line, key=lambda b: b[2]) if b[3]) for line in lines]


def normalize_field(label, lines):
    """Return cleaned text, or None when the crop does not fit the field format."""
    text = " ".join(lines).strip()
    if label == "id_number":
        digits = re.sub(r"\D", "", text)
        return f"{digits[:6]}-{digits[6:8]}-{digits[8:]}" if len(digits) == 12 else None
    if label == "validity":
        dates = re.findall(r"\d{2}/\d{2}/\d{4}", text)
        return " - ".join(dates[:2]) or None
    if label == "gender":
        letters = re.sub(r"[^A-Z]", "", text.upper())
        return ("PEREMPUAN (FEMALE)" if "PEREMP" in letters
                else "LELAKI (MALE)" if "LELAK" in letters else None)
    if label == "religion":
        return "ISLAM" if "ISLAM" in text.upper() else None
    if label == "address":
        return ", ".join(line.strip(" ,") for line in lines if line.strip(" ,")) or None
    return text or None


class RegionDetector:
    def __init__(self, model_path=None, score_threshold=0.6):
        self.model_path = Path(model_path or MODEL_PATH)
        self.score_threshold = score_threshold
        self.model = None
        self.labels = []
        self.training_data = None
        if self.model_path.exists():
            self.model, checkpoint = load_checkpoint(self.model_path)
            self.labels = checkpoint["labels"]
            self.training_data = checkpoint["training_data"]

    @property
    def available(self):
        return self.model is not None

    def detect(self, image):
        """Return the best box per label, as each label occurs once per card."""
        with torch.inference_mode():
            output = self.model([image_to_tensor(image)])[0]
        best = {}
        for box, label_index, score in zip(
            output["boxes"].tolist(), output["labels"].tolist(), output["scores"].tolist()
        ):
            label = self.labels[label_index - 1]
            if score >= self.score_threshold and score > best.get(label, {"score": 0})["score"]:
                best[label] = {"label": label, "score": round(score, 4), "box": [round(v) for v in box]}
        # An image holds one card; keep only the more confident card type.
        cards = sorted((best[c] for c in CARD_LABELS if c in best), key=lambda r: -r["score"])
        for loser in cards[1:]:
            del best[loser["label"]]
        return list(best.values())

    def read_regions(self, image, reader):
        """Detect regions and run EasyOCR on each text crop."""
        regions = self.detect(image)
        for region in regions:
            if region["label"] in TEXT_LABELS:
                region["text"] = self._read_crop(image, region, reader)
        return regions

    @staticmethod
    def _read_crop(image, region, reader):
        label = region["label"]
        height, width = image.shape[:2]
        x1, y1, x2, y2 = region["box"]
        pad = max(4, round(0.08 * min(x2 - x1, y2 - y1)))
        crop = image[max(0, y1 - pad):min(height, y2 + pad), max(0, x1 - pad):min(width, x2 + pad)]
        if crop.size == 0:
            return None
        scale = MIN_CROP_HEIGHT.get(label, DEFAULT_MIN_CROP_HEIGHT) / crop.shape[0]
        if scale > 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        results = reader.readtext(crop, detail=1, allowlist=CROP_ALLOWLIST.get(label))
        return normalize_field(label, join_ocr_lines(results))
