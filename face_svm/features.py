"""Block-mean features, preserving the original image-level normalization."""

from __future__ import annotations

import numpy as np
from PIL import Image


def block_mean_features(
    image: Image.Image, image_size: int = 128, block_size: int = 8
) -> np.ndarray:
    """Resize a grayscale image and return its normalized block means.

    The square image is divided into non-overlapping blocks. Each block
    contributes one feature, in row-major order. Min-max normalization is
    performed within each image; a uniform image produces a zero vector.
    No constant bias feature is needed because the SVM learns an intercept.
    """
    if image_size <= 0 or block_size <= 0 or image_size % block_size:
        raise ValueError("image_size and block_size must be positive and divisible.")

    resized = image.convert("L").resize(
        (image_size, image_size), resample=Image.Resampling.BICUBIC
    )
    pixels = np.asarray(resized, dtype=np.float64)
    n_blocks = image_size // block_size
    means = pixels.reshape(n_blocks, block_size, n_blocks, block_size).mean(
        axis=(1, 3)
    ).ravel()

    span = means.max() - means.min()
    if span == 0:
        return np.zeros_like(means)
    return (means - means.min()) / span
