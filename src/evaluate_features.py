from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
from config import OUTPUT_DIR

os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / "matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import AUGMENTED_DATASET_DIR, CLEAN_DATASET_DIR, MODELS_DIR, N_FOLDS, PLOTS_DIR, RANDOM_SEED, REPORTS_DIR
from image_processing import clean_image


def hog_features(array: np.ndarray, cell_size: int = 8, bins: int = 9) -> np.ndarray:
    gy, gx = np.gradient(array)
    magnitude = np.sqrt(gx**2 + gy**2)
    angle = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0
    h, w = array.shape
    cells_y = h // cell_size
    cells_x = w // cell_size
    features = []
    for y in range(cells_y):
        for x in range(cells_x):
            ys = slice(y * cell_size, (y + 1) * cell_size)
            xs = slice(x * cell_size, (x + 1) * cell_size)
            hist, _ = np.histogram(angle[ys, xs], bins=bins, range=(0, 180), weights=magnitude[ys, xs])
            hist = hist.astype(np.float32)
            features.append(hist / (np.linalg.norm(hist) + 1e-6))
    return np.concatenate(features)


def lbp_histogram(array: np.ndarray) -> np.ndarray:
    center = array[1:-1, 1:-1]
    codes = np.zeros_like(center, dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = array[1 + dy : array.shape[0] - 1 + dy, 1 + dx : array.shape[1] - 1 + dx]
        codes |= ((neighbor >= center) << bit).astype(np.uint8)
    hist, _ = np.histogram(codes, bins=32, range=(0, 256), density=True)
    return hist.astype(np.float32)


def image_features_from_array(gray: np.ndarray) -> np.ndarray:
    image = Image.fromarray(np.uint8(np.clip(gray, 0.0, 1.0) * 255), mode="L")
    image = ImageOps.pad(image, (96, 96), method=Image.Resampling.BICUBIC, color=0)
    array = np.asarray(image, dtype=np.float32) / 255.0
    small = np.asarray(image.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    hist_gray, _ = np.histogram(array, bins=32, range=(0, 1), density=True)
    gy, gx = np.gradient(array)
    edge_mag = np.sqrt(gx**2 + gy**2)
    edge_stats = np.array(
        [
            float(edge_mag.mean()),
            float(edge_mag.std()),
            float(np.percentile(edge_mag, 75)),
            float(np.percentile(edge_mag, 95)),
            float(array.mean()),
            float(array.std()),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(
        np.concatenate([small.flatten(), hog_features(array), lbp_histogram(array), hist_gray.astype(np.float32), edge_stats])
    )


def image_features(path: Path) -> np.ndarray:
    return image_features_from_array(clean_image(path))


def load_split(split: str, dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    class_names = sorted(path.name for path in dataset_dir.iterdir() if path.is_dir())
    features = []
    labels = []
    for label, class_name in enumerate(class_names):
        for path in sorted((dataset_dir / class_name / split).glob("*.png")):
            features.append(image_features(path))
            labels.append(label)
    return np.asarray(features, dtype=np.float32), np.asarray(labels), class_names


def build_classifier():
    return make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=8.0, gamma="scale", class_weight="balanced", probability=True, random_state=RANDOM_SEED),
    )


def save_confusion_matrix(y_true, y_pred, class_names, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=class_names).plot(ax=ax, cmap="Blues")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_roc_curve(y_true, probabilities, class_names, output_path: Path) -> dict:
    fig, ax = plt.subplots(figsize=(6, 5))
    fpr, tpr, _ = roc_curve(y_true, probabilities[:, 1])
    auc = float(roc_auc_score(y_true, probabilities[:, 1]))
    ax.plot(fpr, tpr, label=f"{class_names[1]} AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return {class_names[1]: auc}


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    x_cv, y_cv, class_names = load_split("train", CLEAN_DATASET_DIR)
    x_train, y_train, _ = load_split("train", AUGMENTED_DATASET_DIR)
    x_test, y_test, _ = load_split("test", CLEAN_DATASET_DIR)

    fold_reports = []
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    for fold, (train_idx, val_idx) in enumerate(skf.split(x_cv, y_cv), start=1):
        print(f"Evaluating classical fallback fold {fold}/{N_FOLDS}...")
        model = build_classifier()
        model.fit(x_cv[train_idx], y_cv[train_idx])
        predictions = model.predict(x_cv[val_idx])
        probabilities = model.predict_proba(x_cv[val_idx])
        save_confusion_matrix(y_cv[val_idx], predictions, class_names, PLOTS_DIR / f"fallback_fold_{fold}_confusion_matrix.png")
        roc_auc = save_roc_curve(y_cv[val_idx], probabilities, class_names, PLOTS_DIR / f"fallback_fold_{fold}_roc_curve.png")
        fold_reports.append(
            {
                "fold": fold,
                "precision_macro": float(precision_score(y_cv[val_idx], predictions, average="macro", zero_division=0)),
                "recall_macro": float(recall_score(y_cv[val_idx], predictions, average="macro", zero_division=0)),
                "f1_macro": float(f1_score(y_cv[val_idx], predictions, average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(y_cv[val_idx], predictions)),
                "roc_auc": roc_auc,
                "classification_report": classification_report(
                    y_cv[val_idx], predictions, target_names=class_names, zero_division=0, output_dict=True
                ),
            }
        )

    final_model = build_classifier()
    final_model.fit(x_train, y_train)
    probabilities = final_model.predict_proba(x_test)
    predictions = probabilities.argmax(axis=1)
    save_confusion_matrix(y_test, predictions, class_names, PLOTS_DIR / "fallback_test_confusion_matrix.png")
    roc_auc = save_roc_curve(y_test, probabilities, class_names, PLOTS_DIR / "fallback_test_roc_curve.png")
    report = {
        "classes": class_names,
        "model_type": "fallback_sklearn_feature_classifier",
        "note": "This report is generated from cleaned grayscale images using handcrafted grayscale/gradient features. The main CNN implementation is in src/train.py.",
        "cross_validation": fold_reports,
        "test_metrics": {
            "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            "roc_auc": roc_auc,
            "classification_report": classification_report(y_test, predictions, target_names=class_names, zero_division=0, output_dict=True),
        },
    }
    joblib.dump(final_model, MODELS_DIR / "fallback_feature_model.joblib")
    (REPORTS_DIR / "fallback_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORTS_DIR / "classes.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print(f"Saved fallback model to {MODELS_DIR / 'fallback_feature_model.joblib'}")
    print(f"Saved fallback metrics to {REPORTS_DIR / 'fallback_metrics.json'}")


if __name__ == "__main__":
    main()
