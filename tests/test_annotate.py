import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as service
from annotate import FLAGGED, OK, annotate, collect_flags


def make_result(**overrides):
    result = dict.fromkeys(("id_number", "name", "date_of_birth", "gender", "religion", "address",
                            "driving_class", "validity_period"))
    result.update(document_type="MyKad (Malaysian IC)", assessment={"issues": []},
                  detection={"model_used": False})
    return {**result, **overrides}


def test_flagged_region_is_red_and_others_green():
    result = make_result(
        validation={"checks": [
            {"name": "place_of_birth_code", "status": "failed", "detail": "bad code"},
            {"name": "postcode_state", "status": "not_checked", "detail": "none"}]},
        assessment={"issues": [{"issue": "image_blur", "detail": "blurry"}]},
        detection={"model_used": True, "regions": [
            {"label": "id_number", "score": .9, "box": [100, 100, 300, 150], "text": None},
            {"label": "address", "score": .9, "box": [100, 300, 300, 400], "text": None}]})
    assert [(f["region"], f["name"]) for f in collect_flags(result)] == [
        ("id_number", "place_of_birth_code"), (None, "image_blur")]
    output = annotate(np.zeros((500, 1000, 3), np.uint8), result)
    assert tuple(output[150, 200]) == FLAGGED and tuple(output[400, 200]) == OK


@pytest.mark.parametrize("shape", [(40, 60, 3), (3000, 2000, 3)])
def test_annotate_handles_missing_detector_and_any_size(shape):
    assert annotate(np.zeros(shape, np.uint8), make_result()).shape[1] == 1000


def test_endpoint_returns_png_and_rejects_bad_uploads(monkeypatch):
    monkeypatch.setattr(service, "analyze_image", lambda img: make_result())
    client = TestClient(service.app)
    upload = cv2.imencode(".jpg", np.zeros((60, 90, 3), np.uint8))[1].tobytes()
    response = client.post("/api/v1/ocr/annotated", files={"file": ("x.jpg", upload)})
    assert response.headers["content-type"] == "image/png"
    assert cv2.imdecode(np.frombuffer(response.content, np.uint8), 1) is not None
    for path in ("/api/v1/ocr", "/api/v1/ocr/annotated"):
        for body in (b"not an image", b""):
            assert client.post(path, files={"file": ("x.jpg", body)}).status_code == 400
