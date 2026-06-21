from __future__ import annotations

import argparse
import json
import os
import gc
from pathlib import Path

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
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer

from config import (
    AUGMENTED_DATASET_DIR,
    BATCH_SIZE,
    CLEAN_DATASET_DIR,
    EPOCHS,
    MODELS_DIR,
    N_FOLDS,
    PLOTS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    IMAGE_SIZE,
    ANIMAL_CLASS_WEIGHT_MULTIPLIER,
    MIN_PEOPLE_DECISION_THRESHOLD,
)
from model import build_cnn


def best_binary_threshold(y_true: np.ndarray, people_scores: np.ndarray) -> tuple[float, float]:
    best_threshold = 0.5
    best_score = -1.0
    thresholds = np.unique(np.concatenate([np.linspace(0.05, 0.95, 181), np.linspace(0.951, 0.999, 97)]))
    for threshold in thresholds:
        predictions = (people_scores >= threshold).astype(int)
        score = f1_score(y_true, predictions, average="macro", zero_division=0)
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold, best_score


def predictions_from_probabilities(probabilities: np.ndarray, class_names: list[str], threshold: float | None = None) -> np.ndarray:
    if len(class_names) == 2 and threshold is not None:
        return (probabilities[:, 1] >= threshold).astype(int)
    return probabilities.argmax(axis=1)


def load_split(split: str, dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    items: list[tuple[Path, int]] = []
    class_names = sorted(path.name for path in dataset_dir.iterdir() if path.is_dir())
    for label, class_name in enumerate(class_names):
        for path in sorted((dataset_dir / class_name / split).glob("*.png")):
            items.append((path, label))
    x = []
    y = []
    for path, label in items:
        with Image.open(path) as image:
            image = ImageOps.pad(image.convert("L"), IMAGE_SIZE, method=Image.Resampling.LANCZOS, color=0)
            x.append(np.asarray(image, dtype=np.float32) / 255.0)
        y.append(label)
    return np.expand_dims(np.asarray(x), -1), np.asarray(y, dtype=np.int64), class_names


def plot_history(history, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="validation")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_confusion_matrix(y_true, y_pred, class_names, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=class_names).plot(ax=ax, cmap="Blues")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_roc_curve(y_true, probabilities, class_names, output_path: Path) -> dict:
    fig, ax = plt.subplots(figsize=(6, 5))
    lb = LabelBinarizer()
    y_bin = lb.fit_transform(y_true)
    auc_scores = {}
    if len(class_names) == 2:
        fpr, tpr, _ = roc_curve(y_true, probabilities[:, 1])
        auc_scores[class_names[1]] = float(roc_auc_score(y_true, probabilities[:, 1]))
        ax.plot(fpr, tpr, label=f"{class_names[1]} AUC={auc_scores[class_names[1]]:.3f}")
    else:
        for index, class_name in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_bin[:, index], probabilities[:, index])
            auc_scores[class_name] = float(roc_auc_score(y_bin[:, index], probabilities[:, index]))
            ax.plot(fpr, tpr, label=f"{class_name} AUC={auc_scores[class_name]:.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return auc_scores


def callbacks(fold_name: str):
    return [
        __import__("tensorflow").keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        __import__("tensorflow").keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the scratch CNN.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--skip-cv", action="store_true", help="Skip cross-validation and train only the final model.")
    args = parser.parse_args()

    import tensorflow as tf

    tf.keras.utils.set_random_seed(RANDOM_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    x_cv, y_cv, class_names = load_split("train", CLEAN_DATASET_DIR)
    x_train, y_train, _ = load_split("train", AUGMENTED_DATASET_DIR)
    x_test, y_test, _ = load_split("test", CLEAN_DATASET_DIR)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_reports = []

    if args.skip_cv:
        print("Skipping cross-validation for this run.")
    else:
        for fold, (train_idx, val_idx) in enumerate(skf.split(x_cv, y_cv), start=1):
            print(f"Training fold {fold}/{N_FOLDS}...")
            tf.keras.backend.clear_session()
            weights = compute_class_weight("balanced", classes=np.unique(y_cv[train_idx]), y=y_cv[train_idx])
            class_weight = {index: float(weight) for index, weight in enumerate(weights)}
            if class_names and class_names[0] == "animals":
                class_weight[0] *= ANIMAL_CLASS_WEIGHT_MULTIPLIER
            model = build_cnn(len(class_names))
            history = model.fit(
                x_cv[train_idx],
                y_cv[train_idx],
                validation_data=(x_cv[val_idx], y_cv[val_idx]),
                epochs=args.epochs,
                batch_size=BATCH_SIZE,
                class_weight=class_weight,
                callbacks=callbacks(f"fold_{fold}"),
                verbose=2,
            )# each fold stored in history
            probabilities = model.predict(x_cv[val_idx], verbose=0)
            threshold = None
            if len(class_names) == 2:
                threshold, _ = best_binary_threshold(y_cv[val_idx], probabilities[:, 1])
            predictions = predictions_from_probabilities(probabilities, class_names, threshold)
            plot_history(history, PLOTS_DIR / f"fold_{fold}_training_validation_curves.png")
            save_confusion_matrix(y_cv[val_idx], predictions, class_names, PLOTS_DIR / f"fold_{fold}_confusion_matrix.png")
            roc_auc = save_roc_curve(y_cv[val_idx], probabilities, class_names, PLOTS_DIR / f"fold_{fold}_roc_curve.png")
            fold_reports.append(
                {
                    "fold": fold,
                    "precision_macro": float(precision_score(y_cv[val_idx], predictions, average="macro", zero_division=0)),
                    "recall_macro": float(recall_score(y_cv[val_idx], predictions, average="macro", zero_division=0)),
                    "f1_macro": float(f1_score(y_cv[val_idx], predictions, average="macro", zero_division=0)),
                    "accuracy": float(accuracy_score(y_cv[val_idx], predictions)),
                    "decision_threshold": threshold,
                    "roc_auc": roc_auc,
                    "classification_report": classification_report(
                        y_cv[val_idx], predictions, target_names=class_names, zero_division=0, output_dict=True
                    ),
                }
            )
            del model, history
            gc.collect()

    print("Training final augmented model...")
    tf.keras.backend.clear_session()
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train,
        y_train,
        test_size=0.15,
        stratify=y_train,
        random_state=RANDOM_SEED,
    )
    weights = compute_class_weight("balanced", classes=np.unique(y_fit), y=y_fit)
    class_weight = {index: float(weight) for index, weight in enumerate(weights)}
    if class_names and class_names[0] == "animals":
        class_weight[0] *= ANIMAL_CLASS_WEIGHT_MULTIPLIER
    final_model = build_cnn(len(class_names))
    history = final_model.fit(
        x_fit,
        y_fit,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=callbacks("final_model"),
        verbose=2,
    )
    final_model.save(MODELS_DIR / "final_model.keras")
    val_probabilities = final_model.predict(x_val, verbose=0)
    decision_threshold = None
    validation_threshold_score = None
    if len(class_names) == 2:
        decision_threshold, validation_threshold_score = best_binary_threshold(y_val, val_probabilities[:, 1])
        decision_threshold = max(decision_threshold, MIN_PEOPLE_DECISION_THRESHOLD)
        (REPORTS_DIR / "decision_threshold.json").write_text(
            json.dumps(
                {
                    "positive_class": class_names[1],
                    "threshold": decision_threshold,
                    "validation_macro_f1": validation_threshold_score,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    probabilities = final_model.predict(x_test, verbose=0)
    predictions = predictions_from_probabilities(probabilities, class_names, decision_threshold)
    plot_history(history, PLOTS_DIR / "final_training_validation_curves.png")
    save_confusion_matrix(y_test, predictions, class_names, PLOTS_DIR / "final_test_confusion_matrix.png")
    roc_auc = save_roc_curve(y_test, probabilities, class_names, PLOTS_DIR / "final_test_roc_curve.png")

    report = {
        "classes": class_names,
        "training_note": "Cross-validation uses cleaned original training images to avoid augmented-copy leakage. Final model uses the augmented training set and is evaluated on the cleaned held-out test set.",
        "cross_validation": fold_reports,
        "test_metrics": {
            "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "decision_threshold": decision_threshold,
            "validation_threshold_macro_f1": validation_threshold_score,
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            "roc_auc": roc_auc,
            "classification_report": classification_report(y_test, predictions, target_names=class_names, zero_division=0, output_dict=True),
        },
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORTS_DIR / "classes.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print(f"Saved trained model to {MODELS_DIR / 'final_model.keras'}")
    print(f"Saved metrics and plots to {REPORTS_DIR} and {PLOTS_DIR}")


if __name__ == "__main__":
    main()
