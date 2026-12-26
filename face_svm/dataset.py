"""Deterministic loader for the ORL dataset bundled in the repository."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .features import block_mean_features

N_SUBJECTS = 40
IMAGES_PER_SUBJECT = 10


def load_orl(
    data_dir: Path | str, image_size: int = 128, block_size: int = 8
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load 400 expected images with one integer subject label per row.

    The expected layout is ORL/s1/1.pgm through ORL/s40/10.pgm. Missing files
    raise an error rather than silently inserting empty samples.
    Returns the feature matrix, subject labels and relative sample paths.
    """
    root = Path(data_dir)
    expected = [
        (subject, Path(f"s{subject}") / f"{number}.pgm")
        for subject in range(1, N_SUBJECTS + 1)
        for number in range(1, IMAGES_PER_SUBJECT + 1)
    ]
    missing = [str(relative) for _, relative in expected if not (root / relative).is_file()]
    if missing:
        examples = ", ".join(missing[:3])
        raise FileNotFoundError(
            f"ORL dataset is incomplete at {root}: {len(missing)} expected images "
            f"are missing (e.g. {examples})."
        )

    features, labels, sample_paths = [], [], []
    for subject, relative in expected:
        with Image.open(root / relative) as image:
            features.append(block_mean_features(image, image_size, block_size))
        labels.append(subject)
        sample_paths.append(relative.as_posix())

    return np.stack(features), np.asarray(labels, dtype=int), sample_paths
