import copy
import random

import cv2
import numpy as np
import pytest
import torch

from detection.generate_synthetic import available_fonts, draw_license, draw_mykad, place_card
from detection.prepare import split_groups, validate
from region_detector import LABELS, RegionDetector, build_model, join_ocr_lines, normalize_field


def block(x, y, text, height=20):
    return ([[x, y], [x + 50, y], [x + 50, y + height], [x, y + height]], text, .9)


def test_join_ocr_lines_orders_words_within_uneven_lines():
    blocks = [block(100, 10, "BIN"), block(0, 13, "FARID"), block(0, 50, "RAHMAN")]
    assert join_ocr_lines(blocks) == ["FARID BIN", "RAHMAN"]


@pytest.mark.parametrize("label, lines, expected", [
    ("id_number", ["900101-00", "1234"], "900101-00-1234"),
    ("id_number", ["900101-00-123"], None),
    ("validity", ["01/02/2024 - 01/02/2026"], "01/02/2024 - 01/02/2026"),
    ("validity", ["rubbish"], None),
    ("address", ["NO 1,", "JALAN CONTOH"], "NO 1, JALAN CONTOH"),
    ("name", [], None),
    ("gender", ["PEREMPUAN"], "PEREMPUAN (FEMALE)"),
    ("gender", ["LELAKl"], "LELAKI (MALE)"),
    ("gender", ["rubbish"], None),
    ("religion", ["ISLAM"], "ISLAM"),
])
def test_normalize_field(label, lines, expected):
    assert normalize_field(label, lines) == expected


@pytest.mark.parametrize("draw, absent", [(draw_mykad, {"driving_license", "license_class", "validity"}),
                                          (draw_license, {"mykad", "chip", "religion", "gender"})])
def test_synthetic_boxes_stay_inside_image(draw, absent):
    rng, nprng = random.Random(1), np.random.default_rng(1)
    for _ in range(10):
        image, boxes = place_card(rng, nprng, *draw(rng, available_fonts()))
        # Religion is only printed on some cards.
        assert set(boxes) - {"religion"} == set(LABELS) - absent - {"religion"}
        for x, y, w, h in boxes.values():
            assert w > 1 and h > 1 and x >= 0 and y >= 0
            assert x + w <= image.shape[1] + .01 and y + h <= image.shape[0] + .01


@pytest.fixture
def dataset(tmp_path):
    images = []
    for index in range(20):
        name = f"doc{index // 2:02d}__{index % 2}.png"
        cv2.imwrite(str(tmp_path / name), np.full((40, 60, 3), index, np.uint8))
        images.append({"id": index, "file_name": name, "width": 60, "height": 40})
    return tmp_path, {
        "images": images,
        "annotations": [{"id": i, "image_id": i, "category_id": 7, "bbox": [1, 1, 20, 10]} for i in range(20)],
        "categories": [{"id": 7, "name": "name"}],
    }


def test_split_keeps_groups_together(dataset):
    parts = split_groups(dataset[1], .2, .2, seed=3)
    groups = [{i["file_name"].split("__")[0] for i in part["images"]} for part in parts.values()]
    assert sum(map(len, groups)) == len(set().union(*groups)) == 10
    assert sum(len(part["annotations"]) for part in parts.values()) == 20


def test_validate_reports_each_problem(dataset):
    folder, coco = dataset
    assert validate(coco, folder) == []
    bad = copy.deepcopy(coco)
    bad["categories"].append({"id": 8, "name": "hologram"})
    bad["annotations"][0]["bbox"] = [50, 1, 20, 10]
    bad["images"][1].update(width=40, height=60)
    bad["images"][2]["file_name"] = "missing.png"
    (folder / "doc09__1.png").write_bytes((folder / "doc05__0.png").read_bytes())
    text = "\n".join(validate(bad, folder))
    for expected in ("hologram", "bad name box", "EXIF", "missing file", "identical"):
        assert expected in text


def test_detector_is_optional(tmp_path):
    assert not RegionDetector(tmp_path / "none.pt").available


def test_detector_loads_checkpoint_and_keeps_best_regions(tmp_path):
    path = tmp_path / "detector.pt"
    torch.save({"arch": "mobilenet", "labels": LABELS, "training_data": "test",
                "state_dict": build_model("mobilenet", len(LABELS)).state_dict()}, path)
    detector = RegionDetector(path)
    indexes = [LABELS.index(n) + 1 for n in ("mykad", "driving_license", "name", "name", "address")]
    detector.model = lambda images: [{
        "boxes": torch.tensor([[0., 0, 50, 30]] * 5), "labels": torch.tensor(indexes),
        "scores": torch.tensor([.9, .7, .8, .95, .2])}]
    regions = {r["label"]: r["score"] for r in detector.detect(np.zeros((40, 60, 3), np.uint8))}
    assert regions == {"mykad": .9, "name": .95}


def test_api_merges_regions():
    from app import merge_regions

    data = dict.fromkeys(("id_number", "date_of_birth", "name", "address", "gender", "driving_class",
                          "validity_period"))
    data.update(document_type="Unknown", name="PARSED NAME", address="PARSED ADDRESS", driving_class="D")
    filled, replaced = merge_regions(data, [
        {"label": "mykad"}, {"label": "portrait"},
        {"label": "id_number", "text": "900101-00-1234"},
        {"label": "name", "text": "REGION NAME"}, {"label": "address", "text": None},
        {"label": "license_class", "text": "B2"}])
    assert data["name"] == "REGION NAME" and replaced == {"name": "PARSED NAME"}
    assert data["address"] == "PARSED ADDRESS" and data["driving_class"] == "D"
    assert data["document_type"] == "MyKad (Malaysian IC)"
    assert data["date_of_birth"] == "1990-01-01" and data["gender"] == "PEREMPUAN (FEMALE)"
    assert set(filled) == {"document_type", "id_number", "date_of_birth", "gender"}


@pytest.mark.parametrize("text, expected, filled", [("ISLAM", "ISLAM", ["religion"]), (None, None, [])])
def test_detected_religion_replaces_the_default(text, expected, filled):
    from app import merge_regions

    data = {"document_type": "MyKad (Malaysian IC)", "religion": "NON-ISLAM"}
    assert merge_regions(data, [{"label": "religion", "text": text}]) == (filled, {})
    assert data["religion"] == expected
