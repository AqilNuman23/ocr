"""Draw detected regions and flagged checks onto an uploaded image."""
import textwrap

import cv2
import numpy as np

OK, FLAGGED, INK, MUTED = (60, 150, 30), (40, 40, 220), (40, 40, 40), (120, 120, 120)
FONT = cv2.FONT_HERSHEY_SIMPLEX
IMAGE_WIDTH = 1000
FLAG_STATUSES = ("failed", "mismatch", "flagged")
# The region each consistency check is about; other checks concern the whole image.
CHECK_REGIONS = {
    "date_of_birth": "id_number",
    "minimum_age": "id_number",
    "place_of_birth_code": "id_number",
    "gender_parity": "id_number",
    "postcode_state": "address",
}


def collect_flags(result):
    """Return [{"region", "name", "detail"}] for every check that raised a concern."""
    flags = [
        {"region": CHECK_REGIONS.get(check["name"]), "name": check["name"], "detail": check["detail"]}
        for check in result.get("validation", {}).get("checks", [])
        if check["status"] in FLAG_STATUSES
    ]
    flags += [{"region": None, "name": issue["issue"], "detail": issue["detail"]}
              for issue in result["assessment"]["issues"]]
    return flags


def _text(canvas, text, x, y, colour, scale=.6, thickness=1):
    # OpenCV's built-in fonts only cover ASCII.
    text = text.encode("ascii", "replace").decode()
    cv2.putText(canvas, text, (int(x), int(y)), FONT, scale, colour, thickness, cv2.LINE_AA)


def annotate(image, result):
    """Return the image with numbered flags on boxes and a summary panel below."""
    scale = IMAGE_WIDTH / image.shape[1]
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    picture = cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)
    flags = collect_flags(result)
    regions = result["detection"].get("regions", [])

    for region in regions:
        numbers = [str(n) for n, flag in enumerate(flags, 1) if flag["region"] == region["label"]]
        colour = FLAGGED if numbers else OK
        x1, y1, x2, y2 = (round(v * scale) for v in region["box"])
        cv2.rectangle(picture, (x1, y1), (x2, y2), colour, 3 if numbers else 2)
        caption = f"{region['label']} {region['score']:.0%}"
        if numbers:
            caption += f" FLAG {','.join(numbers)}"
        (width, height), _ = cv2.getTextSize(caption, FONT, .45, 1)
        # Captions sit right of small boxes so they do not cover the text above.
        if region["label"] in ("mykad", "driving_license", "portrait"):
            x, y = x1, max(height + 6, y1)
        elif region["label"] == "religion":  # Gender is printed directly to its right.
            x, y = x1, min(y2 + height + 8, picture.shape[0])
        else:
            x, y = min(x2 + 3, picture.shape[1] - width - 6), min(y1 + height + 6, picture.shape[0])
        x = max(0, x)
        cv2.rectangle(picture, (x, y - height - 6), (x + width + 6, y), colour, -1)
        _text(picture, caption, x + 3, y - 4, (255, 255, 255), .45)

    lines = [(f"Document: {result['document_type']}", INK, True)]
    if not result["detection"]["model_used"]:
        lines.append(("No region detector loaded, so no boxes are drawn.", MUTED, False))
    elif not regions:
        lines.append(("The detector found no card regions.", MUTED, False))
    lines.append((f"Flags: {len(flags)}" if flags else "Flags: none raised", FLAGGED if flags else OK, True))
    if "validation" not in result:
        lines.append(("Only image quality was checked. ID number and address checks run on MyKads only.",
                      MUTED, False))
    for number, flag in enumerate(flags, 1):
        lines.append((f"{number}. [{flag['region'] or 'whole image'}] {flag['name']}: {flag['detail']}",
                      FLAGGED, False))
    lines.append(("Extracted fields", INK, True))
    for field in ("id_number", "name", "date_of_birth", "gender", "religion", "address",
                  "driving_class", "validity_period"):
        if result[field]:
            detection = result["detection"]
            from_region = field in detection.get("fields_filled", []) or field in detection.get("fields_replaced", {})
            source = " (from detected region)" if from_region else ""
            lines.append((f"{field}: {result[field]}{source}", INK, False))
    lines.append(("Automated OCR checks only. This does not show whether an ID is genuine or fake.", MUTED, False))

    rows = [(part, colour, bold) for text, colour, bold in lines
            for part in textwrap.wrap(text, 88, subsequent_indent="    ")]
    panel = np.full((len(rows) * 28 + 24, IMAGE_WIDTH, 3), 250, np.uint8)
    for index, (text, colour, bold) in enumerate(rows):
        _text(panel, text, 16, 32 + index * 28, colour, thickness=2 if bold else 1)
    return np.vstack([picture, panel])
