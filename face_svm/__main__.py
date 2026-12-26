"""Command-line entry point: python -m face_svm."""

from __future__ import annotations

import argparse
from pathlib import Path

from .experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a block-mean SVM on the ORL dataset."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("ORL"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kernel", choices=["linear", "rbf"], default="linear")
    parser.add_argument("--c", type=float, default=1.0, help="SVM regularization parameter.")
    parser.add_argument("--cv-folds", type=int, default=0,
                        help="Stratified cross-validation folds on training data (0 disables).")
    args = parser.parse_args()
    try:
        result = run_experiment(
            args.data_dir, args.output_dir, image_size=args.image_size,
            block_size=args.block_size, test_size=args.test_size,
            seed=args.seed, kernel=args.kernel, c=args.c, cv_folds=args.cv_folds,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    summary = result["dataset_summary"]
    metrics = result["test_metrics"]
    print(f"Train/test images: {summary['train_images']}/{summary['test_images']}")
    print(f"Test accuracy: {metrics['accuracy']:.2%}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    if result["training_cross_validation"] is not None:
        cv = result["training_cross_validation"]
        print(f"Training CV accuracy: {cv['mean_accuracy']:.2%} ± {cv['std_accuracy']:.2%}")
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
