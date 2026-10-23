import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.engine.losses import MaskedHuberLoss
from src.engine.training import run_epoch
from src.models.wind_gated_stgnn import WindGatedSTGNN


class WeatherPredictionLSTMTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(31)
        self.x = torch.randn(2, 24, 5, 7)
        self.adjacency = torch.zeros(2, 24, 5, 5, dtype=torch.int8)

    def test_weather_predictions_are_historical_only_and_have_expected_shape(self) -> None:
        model = WindGatedSTGNN(
            use_graph=False,
            gat_out=8,
            lstm_hidden=8,
            gru_hidden=12,
            use_weather_lstm=True,
        ).eval()
        actual_weather_a = torch.randn(2, 24, 5, 2)
        actual_weather_b = torch.randn(2, 24, 5, 2)
        with torch.no_grad():
            prediction_a, predicted_weather_a = model(
                self.x, self.adjacency, actual_weather_a, return_weather_prediction=True
            )
            prediction_b, predicted_weather_b = model(
                self.x, self.adjacency, actual_weather_b, return_weather_prediction=True
            )
            prediction_without_labels, _ = model(
                self.x, self.adjacency, None, return_weather_prediction=True
            )
        self.assertEqual(tuple(predicted_weather_a.shape), (2, 24, 5, 2))
        self.assertEqual(tuple(prediction_a.shape), (2, 24, 5))
        torch.testing.assert_close(predicted_weather_a, predicted_weather_b)
        torch.testing.assert_close(prediction_a, prediction_b)
        torch.testing.assert_close(prediction_a, prediction_without_labels)

    def test_forecast_and_auxiliary_losses_backpropagate_to_weather_lstm(self) -> None:
        model = WindGatedSTGNN(
            use_graph=False,
            gat_out=8,
            lstm_hidden=8,
            gru_hidden=12,
            use_weather_lstm=True,
            weather_loss_weight=0.5,
        )
        prediction, predicted_weather = model(
            self.x, self.adjacency, None, return_weather_prediction=True
        )
        future_weather = torch.randn_like(predicted_weather)
        target = torch.randn_like(prediction)
        mask = torch.ones_like(target)
        loss = ((prediction - target) ** 2).mean() + 0.5 * (
            (predicted_weather - future_weather) ** 2
        ).mean()
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.weather_predictor.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self.assertTrue(any(torch.count_nonzero(gradient) for gradient in gradients))

    def test_training_epoch_uses_weighted_weather_auxiliary_loss(self) -> None:
        model = WindGatedSTGNN(
            use_graph=False,
            gat_out=8,
            lstm_hidden=8,
            gru_hidden=12,
            use_weather_lstm=True,
            weather_loss_weight=0.25,
        )
        future_weather = torch.randn(1, 24, 5, 2)
        target = torch.randn(1, 24, 5)
        mask = torch.ones_like(target)
        loader = DataLoader(
            TensorDataset(
                self.x[:1],
                self.adjacency[:1],
                future_weather,
                target,
                mask,
            ),
            batch_size=1,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        metrics = run_epoch(
            model, loader, torch.device("cpu"), MaskedHuberLoss(), optimizer
        )
        self.assertGreater(metrics["weather_loss"], 0)
        self.assertAlmostEqual(
            metrics["loss"],
            metrics["forecast_loss"] + 0.25 * metrics["weather_loss"],
            places=5,
        )


if __name__ == "__main__":
    unittest.main()
