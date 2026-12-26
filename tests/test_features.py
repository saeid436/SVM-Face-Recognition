import unittest

import numpy as np
from PIL import Image

from face_svm.features import block_mean_features


class BlockMeanTests(unittest.TestCase):
    def test_block_mean_order_and_normalization(self):
        image = Image.fromarray(np.arange(16, dtype=np.uint8).reshape(4, 4))
        np.testing.assert_allclose(
            block_mean_features(image, image_size=4, block_size=2),
            [0, 0.2, 0.8, 1],
        )

    def test_constant_image_has_no_division_by_zero(self):
        image = Image.new("L", (4, 4), color=37)
        np.testing.assert_array_equal(block_mean_features(image, 4, 2), np.zeros(4))

    def test_default_feature_count_and_range(self):
        image = Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8))
        features = block_mean_features(image)
        self.assertEqual(features.shape, (256,))
        self.assertTrue(np.isfinite(features).all())
        self.assertGreaterEqual(features.min(), 0)
        self.assertLessEqual(features.max(), 1)

    def test_invalid_block_sizes_are_rejected(self):
        image = Image.new("L", (4, 4))
        for size, block in [(5, 2), (4, 0), (0, 2)]:
            with self.subTest(size=size, block=block):
                with self.assertRaises(ValueError):
                    block_mean_features(image, size, block)


if __name__ == "__main__":
    unittest.main()
