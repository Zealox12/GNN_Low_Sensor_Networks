from __future__ import annotations

import contextlib
import io
import unittest

import torch

from src.engine.losses import MaskedHuberLoss
from src.engine.training import run_epoch


class _FakeModel:
    mask_offline_sources = False
    graph_mode = "dynamic"
    residual_head = False
    use_weather_lstm = False
    weather_loss_weight = 1.0

    def train(self, _mode: bool) -> None:
        pass

    def __call__(
        self,
        x: torch.Tensor,
        _adjacency: torch.Tensor,
        future_meteo: torch.Tensor,
        **_kwargs: torch.Tensor,
    ) -> torch.Tensor:
        return torch.zeros(
            (
                x.shape[0],
                future_meteo.shape[1],
                x.shape[2],
            ),
            dtype=x.dtype,
            device=x.device,
        )


class RunEpochProgressTests(unittest.TestCase):
    def test_progress_is_opt_in_and_does_not_change_returned_loss(self) -> None:
        batches = []
        for _ in range(2):
            x = torch.zeros((1, 2, 3, 1), dtype=torch.float32)
            adjacency = torch.eye(3).unsqueeze(0).expand(1, 2, 3, 3).clone()
            future_meteo = torch.zeros((1, 2, 3, 1), dtype=torch.float32)
            target = torch.ones((1, 2, 3), dtype=torch.float32)
            mask = torch.ones_like(target)
            batches.append((x, adjacency, future_meteo, target, mask))

        no_progress_output = io.StringIO()
        with contextlib.redirect_stdout(no_progress_output):
            without_progress = run_epoch(
                _FakeModel(),  # type: ignore[arg-type]
                batches,  # type: ignore[arg-type]
                torch.device("cpu"),
                MaskedHuberLoss(),
                progress_every=None,
            )

        progress_output = io.StringIO()
        with contextlib.redirect_stdout(progress_output):
            with_progress = run_epoch(
                _FakeModel(),  # type: ignore[arg-type]
                batches,  # type: ignore[arg-type]
                torch.device("cpu"),
                MaskedHuberLoss(),
                progress_every=50,
                epoch=4,
            )

        self.assertEqual(no_progress_output.getvalue(), "")
        self.assertEqual(without_progress["loss"], with_progress["loss"])
        self.assertIn("epoch 4 val batch 1/2", progress_output.getvalue())


if __name__ == "__main__":
    unittest.main()
