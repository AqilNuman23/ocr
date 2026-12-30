import re
from datetime import date
import cv2
import numpy as np
import easyocr
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, Response
from annotate import annotate
from ocr_assessment import OCRAssessment
from region_detector import RegionDetector

app = FastAPI(title="Malaysian ID & Driving License OCR Service")

# Initialize EasyOCR
reader = easyocr.Reader(['en', 'ms'], gpu=False)
ocr_assessment = OCRAssessment()
region_detector = RegionDetector()

# Static background labels to completely strip from extracted values
STATIC_LABELS = [
    "LESEN MEMANDU", "DRIVING LICENSE", "DRIVING LICENCE", "MALAYSIA", "KAD PENGENALAN", 
    "IDENTITY CARD", "MYKAD", "WARGANEGARA", "NATIONALITY", "PENGENALAN", "IDENTITY NO", 
    "IDENTITY", "KELAS", "CLASS", "TEMPOH", "VALIDITY", "VAIIDIRY", "ALAMAT", "ADDRESS", "AADRESS"
]

MALAYSIAN_STATES = [
    "SELANGOR", "KUALA LUMPUR", "JOHOR", "PENANG", "PULAU PINANG", "PERAK", 
    "KEDAH", "MELAKA", "MALACCA", "NEGERI SEMBILAN", "PAHANG", "KELANTAN", 
    "TERENGGANU", "PERLIS", "SABAH", "SARAWAK", "LABUAN", "PUTRAJAYA"
]

ADDRESS_START_KEYWORDS = [
    "NO", "NO.", "LOT", "JALAN", "JLN", "LORONG", "LRG", "TAMAN", "TMN",
    "KAMPUNG", "KG", "TINGKAT", "BLOK", "BLOCK", "APARTMENT", "PANGSAPURI",
    "POSKOD", "PETI SURAT", "BATU", "SEKSYEN", "BANDAR", "PERSATUAN"
]

MYKAD_PLACE_CODES = set(range(1, 17)) | set(range(21, 60)) | set(range(60, 99))
POSTCODE_STATE_PREFIXES = {
    **{f"{prefix:02d}": "PERLIS" for prefix in (1, 2)},
    **{f"{prefix:02d}": "KEDAH" for prefix in range(5, 10)},
    **{f"{prefix:02d}": "PENANG" for prefix in range(10, 15)},
    **{f"{prefix:02d}": "KELANTAN" for prefix in range(15, 19)},
    **{f"{prefix:02d}": "TERENGGANU" for prefix in range(20, 25)},
    **{f"{prefix:02d}": "PAHANG" for prefix in range(25, 29)},
    "39": "PAHANG",
    **{f"{prefix:02d}": "PERAK" for prefix in range(30, 37)},
    **{f"{prefix:02d}": "SELANGOR" for prefix in range(40, 49)},
    **{f"{prefix:02d}": "KUALA LUMPUR" for prefix in range(50, 61)},
    "62": "PUTRAJAYA",
    "63": "SELANGOR",
    "64": "SELANGOR",
    **{f"{prefix:02d}": "NEGERI SEMBILAN" for prefix in range(70, 74)},
    **{f"{prefix:02d}": "MELAKA" for prefix in range(75, 79)},
    **{f"{prefix:02d}": "JOHOR" for prefix in range(79, 87)},
    "87": "LABUAN",
    **{f"{prefix:02d}": "SABAH" for prefix in range(88, 92)},
    **{f"{prefix:02d}": "SARAWAK" for prefix in range(93, 99)},
}
STATE_ALIASES = {
    "SELANGOR": ("SELANGOR",),
    "MELAKA": ("MELAKA", "MALACCA"),
    "JOHOR": ("JOHOR",),
    "PENANG": ("PENANG", "PULAU PINANG"),
    "KUALA LUMPUR": ("KUALA LUMPUR",),
    "PERAK": ("PERAK",),
    "KEDAH": ("KEDAH",),
    "NEGERI SEMBILAN": ("NEGERI SEMBILAN",),
    "PAHANG": ("PAHANG",),
    "KELANTAN": ("KELANTAN",),
    "TERENGGANU": ("TERENGGANU",),
    "PERLIS": ("PERLIS",),
    "SABAH": ("SABAH",),
    "SARAWAK": ("SARAWAK",),
    "LABUAN": ("LABUAN",),
    "PUTRAJAYA": ("PUTRAJAYA",),
}


def parse_mykad_birth_date(raw_ic, today=None):
    """Return a valid ISO birth date inferred from the IC's YYMMDD prefix."""
    today = today or date.today()
    yy, mm, dd = (int(raw_ic[:2]), int(raw_ic[2:4]), int(raw_ic[4:6]))
    year = (1900 + yy) if yy > today.year % 100 else (2000 + yy)
    try:
        birth_date = date(year, mm, dd)
    except ValueError:
        return None
    return date(year - 100, mm, dd) if birth_date > today else birth_date


def validate_mykad_data(data, image):
    """Return explainable OCR/image-quality signals, not an authenticity verdict."""
    checks = []
    risk_score = 0
    raw_ic = re.sub(r"\D", "", data.get("id_number") or "")

    birth_date = parse_mykad_birth_date(raw_ic) if len(raw_ic) == 12 else None
    if len(raw_ic) != 12:
        checks.append({"name": "id_number", "status": "not_checked", "detail": "A 12-digit IC number was not confidently extracted."})
    elif birth_date is None:
        checks.append({"name": "date_of_birth", "status": "failed", "detail": "The IC number contains an invalid calendar date."})
        risk_score += 40
    else:
        today = date.today()
        age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))
        checks.append({"name": "date_of_birth", "status": "passed", "detail": birth_date.isoformat()})
        if age < 12:
            checks.append({"name": "minimum_age", "status": "flagged", "detail": "The inferred age is under 12; confirm the OCR and registration context."})
            risk_score += 10

    if len(raw_ic) == 12:
        place_code = int(raw_ic[6:8])
        if place_code in MYKAD_PLACE_CODES:
            checks.append({"name": "place_of_birth_code", "status": "passed", "detail": f"Code {place_code:02d} is within an accepted code range."})
        else:
            checks.append({"name": "place_of_birth_code", "status": "failed", "detail": f"Code {place_code:02d} is outside the accepted ranges."})
            risk_score += 25
        parity_gender = "LELAKI (MALE)" if int(raw_ic[-1]) % 2 else "PEREMPUAN (FEMALE)"
        has_gender_text = any(
            "LELAK" in re.sub(r"[^A-Z]", "", text.upper())
            or "PEREMP" in re.sub(r"[^A-Z]", "", text.upper())
            for text in data.get("raw_text", [])
        )
        observed_gender = data.get("gender") if has_gender_text else None
        if observed_gender:
            matches = observed_gender == parity_gender
            checks.append({
                "name": "gender_parity",
                "status": "passed" if matches else "mismatch",
                "detail": "IC-number parity agrees with the OCR gender text." if matches else "IC-number parity conflicts with the OCR gender text.",
            })
            if not matches:
                risk_score += 25
        else:
            checks.append({"name": "gender_parity", "status": "not_checked", "detail": "No printed gender text was confidently recognized."})

    address = data.get("address") or ""
    postcode_match = re.search(r"\b\d{5}\b", address)
    if postcode_match:
        postcode_state = POSTCODE_STATE_PREFIXES.get(postcode_match.group(0)[:2])
        normalized_address = address.upper()
        if postcode_state:
            explicit_states = {
                state for state, aliases in STATE_ALIASES.items()
                if any(re.search(rf"\b{re.escape(alias)}\b", normalized_address) for alias in aliases)
            }
            if len(explicit_states) == 1:
                address_state = next(iter(explicit_states))
                is_consistent = postcode_state == address_state
                checks.append({
                    "name": "postcode_state",
                    "status": "passed" if is_consistent else "mismatch",
                    "detail": f"Postcode prefix {postcode_match.group(0)[:2]} maps to {postcode_state}; address names {address_state}.",
                })
                if not is_consistent:
                    risk_score += 25
            else:
                checks.append({
                    "name": "postcode_state",
                    "status": "not_checked",
                    "detail": "A state name could not be confidently identified in the address.",
                })
        else:
            checks.append({
                "name": "postcode_state",
                "status": "not_checked",
                "detail": "No postcode-prefix mapping is configured for this postcode.",
            })
    else:
        checks.append({
            "name": "postcode_state",
            "status": "not_checked",
            "detail": "No 5-digit postcode was confidently extracted.",
        })

    height, width = image.shape[:2]
    blur_score = float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    image_quality = {
        "width": width,
        "height": height,
        "blur_score": round(blur_score, 2),
        "status": "flagged" if blur_score < 35 else "passed",
    }
    if blur_score < 35:
        checks.append({"name": "image_sharpness", "status": "flagged", "detail": "The image may be too blurry for reliable OCR."})
        risk_score += 10
    checks.append({
        "name": "screen_print_tampering",
        "status": "not_checked",
        "detail": "No calibrated screen/print spoof or image-tampering detector is configured.",
    })

    return {
        "status": "insufficient_data" if len(raw_ic) != 12 else "high_risk" if risk_score >= 25 else "review" if risk_score else "no_rules_flagged",
        "risk_score": min(risk_score, 100),
        "checks": checks,
        "image_quality": image_quality,
        "limitation": "Image-only OCR checks cannot authenticate a MyKad or replace chip, document, or liveness verification.",
    }


def scrub_static_labels(text):
    """
    Completely removes printed background labels from the extracted values
    to ensure only the actual user data is returned.
    """
    cleaned = text
    for label in STATIC_LABELS:
        # Use regex boundary matching to prevent replacing parts of words
        cleaned = re.sub(rf'\b{label}\b', '', cleaned, flags=re.IGNORECASE)
    
    # Strip any stray punctuation, double spaces, and clean up edges
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip(" ,.-/\\{}:;()[]|_'\"")

def get_box_geometry(bbox):
    """Calculates top-Y, bottom-Y, left-X, right-X, and height."""
    x_coords = [p[0] for p in bbox]
    y_coords = [p[1] for p in bbox]
    return min(y_coords), max(y_coords), min(x_coords), max(x_coords), max(y_coords) - min(y_coords)

def parse_document(ocr_results):
    sorted_blocks = sorted(ocr_results, key=lambda item: get_box_geometry(item[0])[0])
    raw_lines = [res[1].strip() for res in sorted_blocks if len(res[1].strip()) > 1]
    
    data = {
        "document_type": "Unknown",
        "id_number": None,
        "date_of_birth": None,
        "name": None,
        "address": None,
        "gender": None,
        "religion": None,
        "driving_class": None,
        "validity_period": None,
        "raw_text": raw_lines
    }

    # Determine document type
    is_license = any(re.search(r'\b(LESEN|MEMANDU|DRIVING|LICENSE)\b', t.upper()) for t in raw_lines)

    # -----------------------------------------------------------------
    # PATH A: DRIVING LICENSE
    # -----------------------------------------------------------------
    if is_license:
        data["document_type"] = "Malaysian Driving License"
        
        name_lines = []
        address_lines = []
        address_started = False
        detected_dates = []

        # Find any dates printed on the card to assemble validity
        for text in raw_lines:
            date_matches = re.findall(r'\b\d{2}/\d{2}/\d{4}\b', text)
            if date_matches:
                detected_dates.extend(date_matches)

        if len(detected_dates) >= 2:
            data["validity_period"] = f"{detected_dates[0]} - {detected_dates[1]}"
        elif len(detected_dates) == 1:
            data["validity_period"] = detected_dates[0]

        for idx, (bbox, text, prob) in enumerate(sorted_blocks):
            text_clean = text.strip()
            upper = text_clean.upper()
            top_y, bottom_y, left_x, right_x, height = get_box_geometry(bbox)

            # Extract 12-digit IC No
            ic_match = re.search(r'\b\d{12}\b', upper.replace(" ", "").replace("-", ""))
            if ic_match:
                raw_ic = ic_match.group(0)
                data["id_number"] = f"{raw_ic[:6]}-{raw_ic[6:8]}-{raw_ic[8:]}"
                
                # Derive DOB and Gender
                birth_date = parse_mykad_birth_date(raw_ic)
                data["date_of_birth"] = birth_date.isoformat() if birth_date else None
                data["gender"] = "LELAKI (MALE)" if int(raw_ic[-1]) % 2 != 0 else "PEREMPUAN (FEMALE)"
                continue

            # Identify Name Block (situated above Nationality/ID row)
            if not data["name"] and idx > 0:
                is_nationality_row = any(term in upper for term in ["WARGANEGARA", "NATIONALITY", "PENGENALAN", "IDENTITY"])
                if is_nationality_row:
                    if name_lines:
                        # Clean and assign Name
                        raw_name = " ".join(name_lines)
                        data["name"] = scrub_static_labels(raw_name)
                    continue
                
                # Skip static headers or date indicators
                if any(term in upper for term in ["MALAYSIA", "LESEN MEMANDU", "DRIVING"]):
                    continue
                
                if upper.isupper() and re.match(r'^[A-Z\s\.\@\'\/]+$', upper):
                    name_lines.append(text_clean)

            # Extract Driving Classes (e.g. B2, D, DA)
            if "KELAS" in upper or "CLASS" in upper:
                if idx + 1 < len(sorted_blocks):
                    data["driving_class"] = sorted_blocks[idx+1][1].strip()
                continue

            # Extract Address
            if "ALAMAT" in upper or "ADDRESS" in upper:
                address_started = True
                continue

            if address_started:
                # Ignore system metadata logos at bottom edge
                if any(term in upper for term in ["JABATAN", "PENGANGKUTAN", "JPJ"]):
                    continue
                address_lines.append(text_clean)

        if address_lines:
            raw_address = ", ".join(address_lines)
            data["address"] = scrub_static_labels(raw_address)
            
        return data

    # -----------------------------------------------------------------
    # PATH B: MYKAD (IC)
    # -----------------------------------------------------------------
    else:
        # Detect global demographic indicators
        for text in raw_lines:
            norm = re.sub(r'[^A-Z]', '', text.upper())
            if "LELAK" in norm or norm.startswith("LEL"):
                data["gender"] = "LELAKI (MALE)"
            elif "PEREMP" in norm or norm.startswith("PEREM"):
                data["gender"] = "PEREMPUAN (FEMALE)"
            if "ISLAM" in norm:
                data["religion"] = "ISLAM"

        ic_index = -1
        id_bottom_y = 0
        for idx, text in enumerate(raw_lines):
            clean_digits = re.sub(r'[^0-9]', '', text)
            if len(clean_digits) == 12:
                raw_ic = clean_digits
                data["document_type"] = "MyKad (Malaysian IC)"
                data["id_number"] = f"{raw_ic[:6]}-{raw_ic[6:8]}-{raw_ic[8:]}"
                
                birth_date = parse_mykad_birth_date(raw_ic)
                data["date_of_birth"] = birth_date.isoformat() if birth_date else None
                
                if not data["gender"]:
                    data["gender"] = "LELAKI (MALE)" if int(raw_ic[-1]) % 2 != 0 else "PEREMPUAN (FEMALE)"
                if not data["religion"]:
                    data["religion"] = "NON-ISLAM"
                
                ic_index = idx
                _, id_bottom_y, _, _, _ = get_box_geometry(sorted_blocks[idx][0])
                break

        if ic_index == -1:
            return data

        candidate_lines = sorted_blocks[ic_index + 1:]
        name_lines = []
        address_lines = []
        address_started = False

        for bbox, text, prob in candidate_lines:
            clean_line = text.strip()
            upper = clean_line.upper().strip()
            norm_letters = re.sub(r'[^A-Z]', '', upper)

            if any(marker in norm_letters for marker in ["WARGANEGARA", "ISLAM", "LELAKI", "PEREMPUAN", "CITIZEN"]):
                continue

            words = upper.split()
            first_word = words[0] if words else ""
            starts_with_address_keyword = any(
                first_word == kw or first_word.startswith("NO") or kw in words[:2]
                for kw in ADDRESS_START_KEYWORDS
            )
            has_postcode = bool(re.search(r'\b\d{5}\b', upper))
            has_state = any(state in upper for state in MALAYSIAN_STATES)
            contains_address_number = bool(re.search(r'\b(NO|LOT)?\s*\d+[A-Z]?\b', upper))

            if starts_with_address_keyword or has_postcode or has_state or contains_address_number:
                address_started = True

            if address_started:
                if address_lines and upper in MALAYSIAN_STATES and upper in address_lines[-1].upper():
                    continue
                address_lines.append(clean_line)
            else:
                if not re.search(r'\d', clean_line):
                    name_lines.append(clean_line)
                else:
                    address_started = True
                    address_lines.append(clean_line)

        if name_lines:
            raw_name = " ".join(name_lines)
            data["name"] = scrub_static_labels(raw_name)
        if address_lines:
            raw_address = ", ".join(address_lines)
            data["address"] = scrub_static_labels(raw_address)

        return data

REGION_FIELDS = {
    "id_number": "id_number",
    "name": "name",
    "address": "address",
    "license_class": "driving_class",
    "validity": "validity_period",
    "gender": "gender",
    "religion": "religion",
}
CARD_DOCUMENT_TYPES = {
    "mykad": "MyKad (Malaysian IC)",
    "driving_license": "Malaysian Driving License",
}


# Region crops read these better than line order, which often appends unrelated text.
REGION_PREFERRED_LABELS = ("name", "address")


def merge_regions(data, regions):
    """Merge text read from detected regions into the parsed fields.

    Name and address prefer the region text. Other fields are only filled when
    the parser left them empty. Returns the filled field names and a dict of
    the parser values that were replaced.
    """
    filled = []
    replaced = {}

    def fill(field, value):
        if value and not data[field]:
            data[field] = value
            filled.append(field)

    for region in regions:
        label = region["label"]
        # NON-ISLAM is only the parser's default when it read no religion text. A detected
        # religion box contradicts it, even if the text inside is unreadable.
        if label == "religion" and data["religion"] == "NON-ISLAM":
            data["religion"] = None
        if label in CARD_DOCUMENT_TYPES and data["document_type"] == "Unknown":
            data["document_type"] = CARD_DOCUMENT_TYPES[label]
            filled.append("document_type")
        elif label in REGION_FIELDS and region["text"]:
            text = region["text"]
            field = REGION_FIELDS[label]
            if label in REGION_PREFERRED_LABELS:
                text = scrub_static_labels(text)
                if text and data[field] and data[field] != text:
                    replaced[field] = data[field]
                    data[field] = text
            fill(field, text)

    if "id_number" in filled:
        raw_ic = data["id_number"].replace("-", "")
        birth_date = parse_mykad_birth_date(raw_ic)
        fill("date_of_birth", birth_date.isoformat() if birth_date else None)
        fill("gender", "LELAKI (MALE)" if int(raw_ic[-1]) % 2 else "PEREMPUAN (FEMALE)")
    return filled, replaced


def decode_image(contents):
    """Return a BGR image, or None when the upload is not a readable image."""
    if not contents:
        return None
    return cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)


def unreadable_image():
    return JSONResponse(status_code=400, content={"detail": "Uploaded file is not a readable image."})


def analyze_image(img):
    """Run OCR, region detection and checks; shared by the JSON and image endpoints."""
    ocr_results = reader.readtext(img, detail=1)
    parsed_output = parse_document(ocr_results)
    detection = {"model_used": region_detector.available}
    if region_detector.available:
        regions = region_detector.read_regions(img, reader)
        filled, replaced = merge_regions(parsed_output, regions)
        detection.update({
            "model_training_data": region_detector.training_data,
            "regions": regions,
            "fields_filled": filled,
            "fields_replaced": replaced,
        })
    parsed_output["detection"] = detection
    if parsed_output["document_type"] == "MyKad (Malaysian IC)":
        parsed_output["validation"] = validate_mykad_data(parsed_output, img)

    parsed_output["assessment"] = ocr_assessment.assess(img, ocr_results, parsed_output)

    return parsed_output


@app.post("/api/v1/ocr", summary="Read a card and return JSON")
async def ocr_card(file: UploadFile = File(...)):
    img = decode_image(await file.read())
    if img is None:
        return unreadable_image()
    return JSONResponse(content=analyze_image(img))


@app.post(
    "/api/v1/ocr/annotated",
    summary="Read a card and return the image with regions and flags marked",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}, "description": "Annotated image"},
               400: {"description": "Not a readable image"}},
)
async def ocr_card_annotated(file: UploadFile = File(...)):
    """Green boxes raised no flag. Red boxes are numbered to match the flags listed below the image."""
    img = decode_image(await file.read())
    if img is None:
        return unreadable_image()
    encoded = cv2.imencode(".png", annotate(img, analyze_image(img)))[1]
    # The output shows personal data, so tell clients not to cache it.
    return Response(encoded.tobytes(), media_type="image/png", headers={"Cache-Control": "no-store"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
