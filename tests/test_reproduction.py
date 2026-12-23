import unittest
import numpy as np

from e30.method import predict
from e30.metrics import measure
from experiments.geometry import place, register, slots
from experiments.tables import tables


class GeometryTests(unittest.TestCase):
    def test_common_support(self):
        image = np.repeat(np.arange(64)[:, None], 1024, axis=1)
        for s in range(-3, 4):
            actual = register(image, s)
            np.testing.assert_array_equal(actual[3:61], image[3-s:61-s])
            self.assertFalse(actual[:3].any() or actual[61:].any())
        with self.assertRaises(ValueError):
            register(image, 4)

    def test_beam_positions_and_masks(self):
        v = np.ones((9,1024), dtype=np.float32) * 8
        v[3, :9] = 0
        arms = place(v)
        np.testing.assert_array_equal(arms["warp9"][slots], v)
        for name in ("linear9","gauss9","edge9","idw9"):
            np.testing.assert_array_equal(arms[name] > 0, arms["warp9"] > 0)
        self.assertTrue(arms["linear10"][11].all())

    def test_plane(self):
        # Vertical wall at x=10 m in the sensor cross-section.
        x = {i: np.full(8, 10/np.cos(np.deg2rad((i-4)*2))) for i in range(9) if i != 4}
        np.testing.assert_allclose(predict(x,4)["plane"], 10, atol=1e-10)

    def test_masked_neighbors(self):
        x = {i: np.zeros(3) for i in range(9) if i != 4}
        x[3][1] = 5
        x[5][2] = 7
        for out in predict(x,4).values():
            np.testing.assert_array_equal(out, [0,5,7])

    def test_missing_predictions(self):
        g = np.full(1024, 4.0)
        p = np.zeros_like(g)
        self.assertEqual(measure(p,g), [1024,0,0,0,4096,0,0])

    def test_table_rows_and_sentinels(self):
        rows = tables()
        self.assertEqual([sum(line.endswith("\\\\") for line in group)
                          for group in rows.values()], [8,6,6,7,4,5,9])
        self.assertIn("47.80", rows["rows30"][6])
        self.assertIn("0.2359", rows["registration"][2])


if __name__ == "__main__":
    unittest.main()

