import unittest

import torch

from src.engine.losses import MaskedHuberLoss, MaskedMSELoss
from src.models.fusion import ForecastFusionHead


class FusionLossTests(unittest.TestCase):
    def test_fusion_shape(self) -> None:
        head = ForecastFusionHead(decoder_channels=12, context_channels=16)
        prediction = head(
            torch.randn(2, 24, 5, 12),
            torch.randn(2, 24, 5, 16),
            torch.randn(2, 24, 5, 2),
        )
        self.assertEqual(tuple(prediction.shape), (2, 24, 5))

    def test_masked_mse_toy_and_finite_gradients(self) -> None:
        prediction = torch.tensor([105.0, 95.0, 30.0], requires_grad=True)
        target = torch.tensor([110.0, float("nan"), 25.0])
        mask = torch.tensor([1.0, 0.0, 1.0])
        loss = MaskedMSELoss()(prediction, target, mask)
        self.assertEqual(float(loss), 25.0)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_masked_huber_and_empty_mask(self) -> None:
        prediction = torch.tensor([105.0, 95.0, 30.0], requires_grad=True)
        target = torch.tensor([110.0, float("nan"), 25.0])
        mask = torch.tensor([1.0, 0.0, 1.0])
        loss = MaskedHuberLoss(delta=1.0)(prediction, target, mask)
        self.assertTrue(torch.allclose(loss, torch.tensor(4.5)))
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

        empty_loss = MaskedHuberLoss()(prediction, target, torch.zeros_like(mask))
        self.assertEqual(float(empty_loss), 0.0)
        prediction.grad = None
        empty_loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertTrue(torch.equal(prediction.grad, torch.zeros_like(prediction.grad)))


if __name__ == "__main__":
    unittest.main()