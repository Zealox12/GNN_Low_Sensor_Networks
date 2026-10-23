import unittest

import numpy as np

from scripts.apply_stale_sensor_edge_cutoff import apply_outgoing_edge_cutoff


class StaleSensorEdgeCutoffTests(unittest.TestCase):
	def test_only_stale_source_outgoing_edges_are_removed_after_threshold(self) -> None:
		adjacency = np.zeros((1, 1, 3, 3), dtype=np.int8)
		adjacency[0, 0, 0, 1] = 1
		adjacency[0, 0, 0, 2] = 1
		adjacency[0, 0, 1, 2] = 1
		streaks = np.array([[[7, 0, 0]]], dtype=np.uint16)

		masked, removed, original = apply_outgoing_edge_cutoff(adjacency, streaks, 6)

		self.assertEqual(removed, 2)
		self.assertEqual(original, 3)
		self.assertEqual(int(masked[0, 0, 0].sum()), 0)
		self.assertEqual(int(masked[0, 0, 1, 2]), 1)

	def test_exact_threshold_does_not_cut(self) -> None:
		adjacency = np.zeros((1, 1, 2, 2), dtype=np.int8)
		adjacency[0, 0, 0, 1] = 1
		streaks = np.array([[[6, 0]]], dtype=np.uint16)

		masked, removed, _ = apply_outgoing_edge_cutoff(adjacency, streaks, 6)

		self.assertEqual(removed, 0)
		self.assertEqual(int(masked.sum()), 1)


if __name__ == "__main__":
	unittest.main()