import unittest

import torch

from src.models.temporal_seq2seq import TemporalSeq2Seq


class TemporalSeq2SeqTests(unittest.TestCase):
    def test_encoder_decoder_shapes_and_masked_teacher_forcing(self) -> None:
        torch.manual_seed(11)
        batch_size, input_steps, horizon, num_nodes = 2, 7, 5, 5
        module = TemporalSeq2Seq(
            input_channels=6, lstm_hidden=8, gru_hidden=12, horizon=horizon
        )
        features = torch.randn(batch_size, input_steps, num_nodes, 6)
        last_pm25 = features[:, -1, :, 0]
        targets = torch.randn(batch_size, horizon, num_nodes)
        targets[0, 0, 0] = float("nan")
        mask = torch.isfinite(targets).float()
        targets[~torch.isfinite(targets)] = 0.0
        targets[0, 1, 0] = float("nan")
        mask[0, 1, 0] = 0.0

        decoded, context = module(
            features,
            last_pm25,
            teacher_targets=targets,
            teacher_mask=mask,
            teacher_forcing_ratio=0.5,
        )
        self.assertEqual(tuple(decoded.shape), (batch_size, horizon, num_nodes, 12))
        self.assertEqual(tuple(context.shape), (batch_size, horizon, num_nodes, 16))
        self.assertTrue(torch.isfinite(decoded).all())
        self.assertTrue(torch.isfinite(context).all())


if __name__ == "__main__":
    unittest.main()