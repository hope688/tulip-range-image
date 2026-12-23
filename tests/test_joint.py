import unittest
from experiments.joint import joint_rows, sensitivity


class NewResults(unittest.TestCase):
    def test_joint_table_and_intervals(self):
        rows = joint_rows()
        self.assertEqual(len(rows), 4)
        self.assertIn("0.1785", rows[-1])

    def test_threshold_grid(self):
        grid = sensitivity()
        for name in ("early", "late"):
            self.assertGreater(grid[name][0], grid[name][2])
        self.assertLess(grid["kitti"][1], grid["kitti"][2])
