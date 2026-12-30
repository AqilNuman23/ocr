import argparse
from pathlib import Path

import cv2
import easyocr
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ocr_assessment import FEATURE_NAMES, extract_assessment_features


def load_samples(csv_path):
    frame = pd.read_csv(csv_path)
    required = {"image_path", "needs_review"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    if not bool(frame["needs_review"].dropna().isin([0, 1]).all()):
        raise ValueError("needs_review must contain only 0 or 1")
    return frame


def build_feature_rows(frame):
    reader = easyocr.Reader(["en", "ms"], gpu=False)
    rows = []
    for _, sample in frame.iterrows():
        image_path = Path(sample["image_path"])
        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Unreadable training image: {image_path}")
        ocr_results = reader.readtext(image, detail=1)
        features = extract_assessment_features(image, ocr_results)
        rows.append([features[name] for name in FEATURE_NAMES])
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Train an open-source OCR human-review classifier."
    )
    parser.add_argument(
        "--data",
        default="training/data/example.csv",
        help="CSV with image_path and needs_review columns.",
    )
    parser.add_argument(
        "--output",
        default="models/assessment.joblib",
        help="Where to save the trained model.",
    )
    args = parser.parse_args()

    frame = load_samples(args.data)
    if len(frame) < 10:
        raise ValueError("Provide at least 10 labelled, consented samples.")
    if frame["needs_review"].nunique() < 2:
        raise ValueError("Training data must include both correct and needs-review labels.")

    X = build_feature_rows(frame)
    y = frame["needs_review"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, list(model.classes_).index(1)]

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("ROC AUC:", round(roc_auc_score(y_test, probabilities), 4))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    print(f"Saved model to {output}")


if __name__ == "__main__":
    main()
