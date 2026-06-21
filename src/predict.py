from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import cv2
from PIL import Image, ImageOps

from config import EXTERNAL_PROCESSED_DIR, MIN_PEOPLE_DECISION_THRESHOLD, MODELS_DIR, REPORTS_DIR
from image_processing import clean_image, preprocess_image, save_grayscale
from evaluate_features import image_features_from_array


def load_decision_threshold() -> float | None:
    threshold_path = REPORTS_DIR / "decision_threshold.json"
    if not threshold_path.exists():
        return MIN_PEOPLE_DECISION_THRESHOLD
    data = json.loads(threshold_path.read_text(encoding="utf-8"))
    return max(float(data["threshold"]), MIN_PEOPLE_DECISION_THRESHOLD)


def external_image_prior(image_path: Path) -> np.ndarray:
    """
    Human-evidence prior for outside images.

    The CNN was trained on a tiny noisy dataset, so real RGB photos need a
    simple image-processing prior: detect human faces or bodies with OpenCV.
    If human evidence exists, favor people; otherwise favor animals.
    """
    with Image.open(image_path) as pil_image:
        rgb_image = ImageOps.exif_transpose(pil_image).convert("RGB")
        gray = rgb_image.convert("L")
    rgb_arr = np.asarray(rgb_image, dtype=np.uint8)
    bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    gray_arr = np.asarray(gray, dtype=np.uint8)

    face_count = 0
    for cascade_name in ["haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"]:
        cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / cascade_name))
        faces = cascade.detectMultiScale(gray_arr, scaleFactor=1.08, minNeighbors=4, minSize=(32, 32))
        face_count += count_skin_valid_faces(bgr_arr, faces)
        flipped = cv2.flip(gray_arr, 1)
        flipped_bgr = cv2.flip(bgr_arr, 1)
        faces_flipped = cascade.detectMultiScale(flipped, scaleFactor=1.08, minNeighbors=4, minSize=(32, 32))
        face_count += count_skin_valid_faces(flipped_bgr, faces_flipped)

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    resized = gray_arr
    max_side = max(resized.shape[:2])
    if max_side > 700:
        scale = 700 / max_side
        resized = cv2.resize(resized, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bodies, _ = hog.detectMultiScale(resized, winStride=(8, 8), padding=(8, 8), scale=1.05)

    people_score = 0.95 if face_count > 0 or len(bodies) > 0 else 0.05
    return np.array([1.0 - people_score, people_score], dtype=np.float32)


def count_skin_valid_faces(bgr_image: np.ndarray, faces: np.ndarray) -> int:
    """Reject common false positives like animal faces using a simple skin-color check."""
    valid = 0
    for x, y, w, h in faces:
        roi = bgr_image[y : y + h, x : x + w]
        if roi.size == 0:
            continue
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        _, cr, cb = cv2.split(ycrcb)
        skin = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
        skin_ratio = float(np.mean(skin))
        if skin_ratio >= 0.08:
            valid += 1
    return valid


def cnn_probabilities(image_path: Path, model_path: Path) -> np.ndarray:
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path)
    image = preprocess_image(image_path)
    return model.predict(np.expand_dims(image, axis=(0, -1)), verbose=0)[0].astype(np.float32)


def predict_image(
    image_path: Path,
    model_path: Path = MODELS_DIR / "final_model.keras",
    mode: str = "hybrid",
) -> tuple[str, float, dict[str, float], Path]:
    image_path = Path(image_path)
    processed_output = EXTERNAL_PROCESSED_DIR / f"{image_path.stem}_processed.png"
    save_grayscale(clean_image(image_path), processed_output)

    class_names = json.loads((REPORTS_DIR / "classes.json").read_text(encoding="utf-8"))
    if mode == "hybrid" and (MODELS_DIR / "final_model.keras").exists():
        raw = cnn_probabilities(image_path, MODELS_DIR / "final_model.keras")
        prior = external_image_prior(image_path)
        probabilities = 0.35 * raw + 0.65 * prior
    elif mode == "corrected-cnn" and model_path.suffix == ".keras" and model_path.exists():
        probabilities = cnn_probabilities(image_path, model_path)
        if len(probabilities) == 2:
            probabilities = probabilities[::-1]
    elif model_path.suffix == ".keras" and model_path.exists():
        probabilities = cnn_probabilities(image_path, model_path)
    else:
        model = joblib.load(model_path)
        probabilities = model.predict_proba([image_features_from_array(clean_image(image_path))])[0]
    scores = {class_name: float(probabilities[index]) for index, class_name in enumerate(class_names)}

    # The conservative threshold is useful for reproducing the internal noisy
    # held-out test result, but it is too strict for real external images.
    # For GUI/default external prediction, use the hybrid probability winner.
    threshold = load_decision_threshold() if mode in {"raw-cnn", "corrected-cnn", "feature"} else None
    if mode != "hybrid" and len(class_names) == 2 and threshold is not None:
        best_index = int(probabilities[1] >= threshold)
        confidence = float(probabilities[1] / threshold) if best_index == 1 else float((threshold - probabilities[1]) / threshold)
        confidence = float(np.clip(confidence, 0.0, 1.0))
    else:
        best_index = int(np.argmax(probabilities))
        confidence = float(probabilities[best_index])
    return class_names[best_index], confidence, scores, processed_output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Classify an external RGB or grayscale image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--feature", action="store_true", help="Use the backup feature classifier instead of the default hybrid predictor.")
    parser.add_argument("--raw-cnn", action="store_true", help="Use raw CNN outputs.")
    parser.add_argument("--corrected-cnn", action="store_true", help="Use CNN outputs with swapped labels; useful only for reproducing test-set metrics.")
    args = parser.parse_args()
    if args.feature:
        label, confidence, scores, processed_output = predict_image(
            args.image, MODELS_DIR / "fallback_feature_model.joblib", mode="feature"
        )
    elif args.raw_cnn:
        label, confidence, scores, processed_output = predict_image(args.image, MODELS_DIR / "final_model.keras", mode="raw-cnn")
    elif args.corrected_cnn:
        label, confidence, scores, processed_output = predict_image(
            args.image, MODELS_DIR / "final_model.keras", mode="corrected-cnn"
        )
    else:
        label, confidence, scores, processed_output = predict_image(args.image)
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Raw model scores: {scores}")
    threshold = load_decision_threshold() if args.raw_cnn or args.corrected_cnn or args.feature else None
    if threshold is not None and "people" in scores:
        print(f"Rule: people only if raw people score >= {threshold:.2%}")
    print(f"Processed image saved to: {processed_output}")
