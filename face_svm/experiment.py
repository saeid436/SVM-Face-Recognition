"""Reproducible evaluation for the closed-set ORL identification task."""

from __future__ import annotations

import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC

from .dataset import load_orl


def make_classifier(kernel: str = "linear", c: float = 1.0) -> OneVsRestClassifier:
    """Build a multiclass SVM using one binary classifier per identity."""
    if kernel not in {"linear", "rbf"}:
        raise ValueError("kernel must be linear or rbf.")
    if not np.isfinite(c) or c <= 0:
        raise ValueError("c must be a finite positive number.")
    return OneVsRestClassifier(SVC(kernel=kernel, C=c, gamma="scale"))


def stratified_indices(
    labels: np.ndarray, test_size: float = 0.3, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint, reproducible indices preserving class proportions."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    # Stratification retains all 40 identities in both subsets for the default.
    return train_test_split(
        np.arange(labels.size), test_size=test_size, random_state=seed, stratify=labels
    )


def save_confusion_matrix(matrix: np.ndarray, labels: np.ndarray, path: Path) -> None:
    """Write a readable plot with a fixed label order and count color scale."""
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(matrix, cmap="Blues", interpolation="nearest", vmin=0)
    ax.set(
        title="ORL face identification — test confusion matrix",
        xlabel="Predicted subject",
        ylabel="True subject",
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
    )
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(im, ax=ax, label="Image count", shrink=0.82,
                 ticks=np.arange(int(matrix.max()) + 1))
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def run_experiment(
    data_dir: Path | str,
    output_dir: Path | str,
    *,
    image_size: int = 128,
    block_size: int = 8,
    test_size: float = 0.3,
    seed: int = 42,
    kernel: str = "linear",
    c: float = 1.0,
    cv_folds: int = 0,
) -> dict:
    """Train on a stratified split, evaluate held-out images and save artifacts.

    Optional cross-validation runs on the training subset only; the held-out
    test set is never used to fit or cross-validate the classifier.
    """
    x, y, sample_paths = load_orl(data_dir, image_size, block_size)
    train, test = stratified_indices(y, test_size, seed)
    labels = np.unique(y)
    if not (np.array_equal(np.unique(y[train]), labels)
            and np.array_equal(np.unique(y[test]), labels)):
        raise ValueError("Every identity must have at least one train and test image.")

    model = make_classifier(kernel, c)
    cv_results = None
    if cv_folds:
        min_class_count = int(np.unique(y[train], return_counts=True)[1].min())
        if not 2 <= cv_folds <= min_class_count:
            raise ValueError(
                f"cv_folds must be 0 (disabled) or 2 to {min_class_count}."
            )
        folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        scores = cross_val_score(model, x[train], y[train], cv=folds, scoring="accuracy")
        cv_results = {
            "folds": cv_folds,
            "split": "training subset only",
            "accuracy_per_fold": scores.tolist(),
            "mean_accuracy": float(scores.mean()),
            "std_accuracy": float(scores.std(ddof=0)),
        }

    model.fit(x[train], y[train])
    predictions = model.predict(x[test])
    precision, recall, f1, _ = precision_recall_fscore_support(
        y[test], predictions, labels=labels, average="macro", zero_division=0
    )
    matrix = confusion_matrix(y[test], predictions, labels=labels)
    result = {
        "task": "closed-set identification",
        "dataset": "ORL (40 subjects, 10 images per subject)",
        "configuration": {
            "image_size": image_size,
            "block_size": block_size,
            "features_per_image": x.shape[1],
            "test_size": test_size,
            "random_seed": seed,
            "svm_strategy": "one_vs_rest",
            "kernel": kernel,
            "C": c,
            "gamma": "scale",
        },
        "dataset_summary": {
            "images": int(y.size),
            "subjects": int(labels.size),
            "train_images": int(train.size),
            "test_images": int(test.size),
        },
        "test_metrics": {
            "accuracy": float(accuracy_score(y[test], predictions)),
            "correct_predictions": int(np.count_nonzero(predictions == y[test])),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(f1),
        },
        "training_cross_validation": cv_results,
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "pillow": version("Pillow"),
            "scikit_learn": version("scikit-learn"),
            "matplotlib": version("matplotlib"),
        },
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sample", "true_subject", "predicted_subject"])
        writer.writerows(
            (sample_paths[idx], int(actual), int(predicted))
            for idx, actual, predicted in zip(test, y[test], predictions)
        )
    np.savetxt(output / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    save_confusion_matrix(matrix, labels, output / "confusion_matrix.png")
    (output / "classification_report.txt").write_text(
        classification_report(y[test], predictions, labels=labels, zero_division=0),
        encoding="utf-8",
    )
    return result
