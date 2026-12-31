"""Fast synthetic contract tests for paired direction, time and gradients."""
import unittest
import jax
import jax.numpy as jnp
import numpy as np

from differential import change, delta_loss, train_scales


class LossTest(unittest.TestCase):
    def setUp(self):
        self.zero = jnp.zeros((3, 2, 2, 20, 12))
        self.scale = jnp.ones((2, 2))

    def test_axes_sign_and_valid_time(self):
        y = self.zero.at[:, 0, 1, :5, 2].set(.5).at[:, 1, 0, :5, 7].set(1.)
        y = y.at[:, 0, 1, :5, 1].set(50.).at[:, :, 1, 5:, :].set(50.)
        expected = np.zeros((3, 2, 5, 2))
        expected[:, 0, :, 0] = .5
        expected[:, 1, :, 1] = -1.
        np.testing.assert_array_equal(change(y), expected)
        self.assertAlmostEqual(float(delta_loss(y, self.zero, self.scale)), .15625, places=6)

    def test_common_mode_and_swap(self):
        y = jax.random.normal(jax.random.key(7), self.zero.shape)
        self.assertAlmostEqual(float(delta_loss(y, y, self.scale)), 0.)
        self.assertAlmostEqual(float(delta_loss(y + 2, y, self.scale)), 0., places=6)
        self.assertAlmostEqual(float(delta_loss(y, -y, self.scale)),
                               float(delta_loss(y[:, :, ::-1], -y[:, :, ::-1], self.scale)), places=6)

    def test_gradients(self):
        y = self.zero.at[:, 1, 1, :5, 1].set(.25)
        gp, gt = jax.grad(delta_loss, argnums=(0, 1))(self.zero, y, self.scale)
        self.assertEqual(np.count_nonzero(gp), 30)
        np.testing.assert_array_equal(gp[:, :, 0], -gp[:, :, 1])
        self.assertTrue(np.all(gp[:, 1, 1, :5, 1] < 0))
        self.assertEqual(np.count_nonzero(gt), 0)

    def test_split_guard(self):
        with self.assertRaises(ValueError):
            train_scales(dict(g=np.arange(45)))
        with self.assertRaises(ValueError):
            change(self.zero[:, :, 0])


if __name__ == '__main__':
    unittest.main()
