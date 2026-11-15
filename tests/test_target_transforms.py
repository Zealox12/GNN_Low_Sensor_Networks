import unittest

import numpy as np

from src.engine.target_transforms import inverse_transform


class InverseTransformTests(unittest.TestCase):
    def test_round_trip_for_each_variant(self) -> None:
        mean, std = 1.75, 0.8
        raw = np.array([0.0, 2.5, 18.0, 73.0], dtype=np.float64)
        for variant in ("A", "B", "C", "D", "F"):
            with self.subTest(variant=variant):
                transformed = raw if variant == "A" else np.log1p(raw)
                standardized = (transformed - mean) / std
                restored = inverse_transform(standardized, variant, mean, std)
                np.testing.assert_allclose(restored, raw, rtol=1e-12, atol=1e-12)

    def test_log_variants_clamp_negative_inverse_values(self) -> None:
        standardized = np.array([-100.0, 0.0], dtype=np.float32)
        for variant in ("B", "C"):
            with self.subTest(variant=variant):
                restored = inverse_transform(standardized, variant, 0.0, 1.0)
                self.assertTrue(np.all(restored >= 0))
                self.assertEqual(restored[0], 0)

    def test_d_and_f_inverse_does_not_clip_negative_values(self) -> None:
        standardized = np.array([-2.0], dtype=np.float64)
        expected = np.expm1(standardized)
        for variant in ("D", "F"):
            with self.subTest(variant=variant):
                restored = inverse_transform(standardized, variant, 0.0, 1.0)
                np.testing.assert_array_equal(restored, expected)

    def test_rejects_invalid_variant_or_scaler(self) -> None:
        with self.assertRaises(ValueError):
            inverse_transform(np.array([0.0]), "X", 0.0, 1.0)
        with self.assertRaises(ValueError):
            inverse_transform(np.array([0.0]), "A", 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
