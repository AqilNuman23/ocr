# Malaysian ID and Driving License OCR Service

A FastAPI-based OCR service that extracts structured information from images of Malaysian identity cards (MyKad) and Malaysian driving licenses.

The service uses EasyOCR to recognize text and OpenCV to decode uploaded images. It detects whether the document is a MyKad or driving license, organizes OCR results into a JSON response, and performs basic consistency checks for MyKad images.

## Features

- Detects MyKad and Malaysian driving licenses
- Extracts identity and driving-license details:
  - Document type
  - 12-digit IC number
  - Date of birth
  - Name
  - Address
  - Gender
  - Religion
  - Driving class
  - License validity period
- Returns the original recognized text as `raw_text`
- Infers MyKad date of birth and gender from the IC number
- Checks MyKad:
  - Calendar validity of the birth date
  - Birth-place code format
  - Gender parity
  - Postcode/state consistency
  - Approximate image sharpness
- Provides Swagger UI for interactive API testing
- Runs locally with Python or as a Docker container
- Includes an optional open-source, local OCR human-review classifier

## Train the Optional Assessment Model

The base API includes explainable blur, contrast, and OCR-confidence checks. For a learned review prioritization model, collect consented and anonymized training samples and create `training/data/dataset.csv`:

```csv
image_path,needs_review
consented-samples/clear-001.jpg,0
consented-samples/blurry-001.jpg,1
```

Install the training dependency:

```bash
pip install -r requirements.txt
```

Train and evaluate a logistic-regression model using EasyOCR, OpenCV, scikit-learn, and joblib:

```bash
python train_assessment.py --data training/data/dataset.csv --output models/assessment.joblib
```

Restart the API after training. The API automatically loads `models/assessment.joblib` and reports `model_used: true`. Set `OCR_ASSESSMENT_MODEL` to use a different model path.

## Train the Optional Region Detector

A TorchVision Faster R-CNN model can locate the card, portrait, and text fields. Each text region is then cropped and read by EasyOCR. Follow [detection/README.md](detection/README.md) to generate synthetic data, annotate permitted images in CVAT, and train locally.

The API loads `models/detector.pt` at startup if it exists; set `OCR_DETECTOR_MODEL` to use a different path. Responses always include a `detection` object:

- `model_used`: whether a detector was loaded
- `model_training_data`: what the detector was trained on, for example `synthetic`
- `regions`: label, score, `[x1, y1, x2, y2]` box, and `text` for text regions
- `fields_filled`: top-level fields that were empty after text parsing and were filled from a region
- `fields_replaced`: the parser's original `name` or `address` when region text replaced it

For `name` and `address`, text from the detected region replaces the parser's value. Other fields keep the value the parser read. The one exception is `religion`: `NON-ISLAM` is only the parser's default, so a detected religion box replaces it with `ISLAM`, or with `null` if the text is unreadable. Detecting a card region does not authenticate a document.

## API

### Upload a document

```http
POST /api/v1/ocr
Content-Type: multipart/form-data
```

Field:

| Field | Type | Required | Description |
|---|---|---:|---|
| `file` | Image file | Yes | MyKad or Malaysian driving license image |

Example request:

```bash
curl -X POST "http://localhost:8000/api/v1/ocr" \
  -F "file=@/path/to/document.jpg"
```

Example response:

```json
{
  "document_type": "MyKad (Malaysian IC)",
  "id_number": "YYMMDD-PP-XXXX",
  "date_of_birth": "YYYY-MM-DD",
  "name": "EXAMPLE NAME",
  "address": "Example address",
  "gender": "LELAKI (MALE)",
  "religion": "ISLAM",
  "driving_class": null,
  "validity_period": null,
  "raw_text": [
    "Recognized text"
  ],
  "validation": {
    "status": "no_rules_flagged",
    "risk_score": 0,
    "checks": [],
    "image_quality": {
      "width": 1280,
      "height": 720,
      "blur_score": 100.0,
      "status": "passed"
    },
    "limitation": "Image-only OCR checks cannot authenticate a MyKad or replace chip, document, or liveness verification."
  }
}
```

> OCR accuracy varies with image quality, lighting, blur, glare, card layout, and perspective.

### Get an annotated image

`POST /api/v1/ocr/annotated` takes the same upload and returns a PNG, which Swagger UI displays inline. Green boxes raised no flag. Red boxes are numbered to match the flags listed under the image. Boxes need a trained region detector; without one, only the summary is added.

## Validation Limitations

The `validation` section is not an authenticity verdict. It reports explainable, image-only consistency signals based on OCR output and basic image properties.

It does not verify the physical document, MyKad chip data, government records, photograph identity, or tamper resistance. Use an officially approved verification process for identity authentication.

## Requirements

- Python 3.10+
- FastAPI
- Uvicorn
- python-multipart
- EasyOCR
- OpenCV
- NumPy

## Local Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Start the server:

```bash
python app.py
```

The API will be available at:

- API: http://localhost:8000
- Swagger documentation: http://localhost:8000/docs
- OpenAPI JSON: http://localhost:8000/openapi.json

## Docker

Build the image:

```bash
docker build -t malaysian-ocr .
```

Run the container:

```bash
docker run --rm -p 8000:8000 malaysian-ocr
```

Trained models are not built into the image. To use them, mount the folder:

```bash
docker run --rm -p 8000:8000 -v "${PWD}/models:/app/models:ro" malaysian-ocr
```

Then open http://localhost:8000/docs.

## Project Structure

```text
.
├── app.py                 # FastAPI application, OCR parsing, and MyKad validation
├── annotate.py            # Draws regions and flags onto the uploaded image
├── ocr_assessment.py      # Optional human-review classifier
├── train_assessment.py    # Trains the human-review classifier
├── region_detector.py     # Optional card/field detector used by the API
├── detection/             # Synthetic data, dataset checks, training, evaluation
├── tests/                 # Region-detection tests
├── training/data/         # Local datasets (ignored by Git)
├── Dockerfile             # Container setup for the OCR service
└── README.md              # Project documentation
```

## Privacy and Security

Uploaded identity documents may contain sensitive personal data. In production:

- Use HTTPS
- Apply authentication and authorization
- Limit uploaded file size and accepted media types
- Add request rate limiting
- Avoid logging IC numbers or raw OCR text
- Delete uploaded images after processing
- Do not store identity data without a clear lawful purpose and retention policy
