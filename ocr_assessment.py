import os
from pathlib import Path

import cv2
import numpy as np

try:
    import joblib
except ImportError:
    joblib = None


MODEL_PATH = Path(os.environ.get(
    "OCR_ASSESSMENT_MODEL",
    Path(__file__).resolve().parent / "models" / "assessment.joblib",
))

FEATURE_NAMES = [
    "blur_score",
    "mean_ocr_confidence",
    "min_ocr_confidence",
    "ocr_block_count",
    "contrast",
    "width",
    "height",
]


def extract_assessment_features(image, ocr_results):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    probabilities = [float(item[2]) for item in ocr_results]

    return {
        "blur_score": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "mean_ocr_confidence": round(float(np.mean(probabilities)), 4) if probabilities else 0.0,
        "min_ocr_confidence": round(float(np.min(probabilities)), 4) if probabilities else 0.0,
        "ocr_block_count": len(ocr_results),
        "contrast": round(float(np.std(gray)), 2),
        "width": width,
        "height": height,
    }


class OCRAssessment:
    def __init__(self, model_path=None):
        self.model_path = Path(model_path or MODEL_PATH)
        self.model = None
        if joblib is not None and self.model_path.exists():
            self.model = joblib.load(self.model_path)

    def assess(self, image, ocr_results, validation=None):
        features = extract_assessment_features(image, ocr_results)
        predicted_probability = None
        model_used = False

        if self.model is not None:
            values = np.array([[features[name] for name in FEATURE_NAMES]], dtype=float)
            if hasattr(self.model, "predict_proba"):
                probability = self.model.predict_proba(values)[0]
                labels = list(getattr(self.model, "classes_", [0, 1]))
                if 1 in labels:
                    predicted_probability = round(float(probability[labels.index(1)]), 4)
                model_used = True

        issues = []
        if features["blur_score"] < 35:
            issues.append({
                "issue": "image_blur",
                "confidence": 0.80,
                "detail": "The image may be too blurry for reliable OCR.",
            })
        if features["mean_ocr_confidence"] and features["mean_ocr_confidence"] < 0.60:
            issues.append({
                "issue": "low_ocr_confidence",
                "confidence": round(1 - features["mean_ocr_confidence"], 4),
                "detail": "OCR confidence is low across recognized text blocks.",
            })
        if features["contrast"] < 35:
            issues.append({
                "issue": "low_contrast",
                "confidence": 0.70,
                "detail": "The image has low contrast.",
            })
        if not ocr_results:
            issues.append({
                "issue": "no_text_detected",
                "confidence": 1.00,
                "detail": "No text blocks were detected.",
            })

        if predicted_probability is not None:
            issues.append({
                "issue": "trained_review_flag",
                "confidence": predicted_probability,
                "detail": "The optional trained model predicted whether human review is likely.",
            })
            status = "review" if predicted_probability >= 0.50 else "no_model_flag"
        elif issues:
            status = "review"
        else:
            status = "no_rules_flagged"

        return {
            "status": status,
            "model_used": model_used,
            "features": features,
            "issues": issues,
            "limitation": (
                "This is an OCR-quality and consistency assessment, not an identity-authentication verdict."
            ),
        }
