import unittest
import numpy as np
from fdtd_study.analyze import (
    estimate_frequency, synthetic_signal, relative_error, MODES, STEPS, LENGTHS, C, CFL,
)
from fdtd_study.room_modes import fdtd_frequency


class FrequencyTests(unittest.TestCase):
    def test_known_frequencies(self):
        for f in (34.317, 57.1666666667, 223.4567, 750.123):
            for dt in (0.0001, 0.0003):
                with self.subTest(f=f, dt=dt):
                    t, p = synthetic_signal(f, dt, amplitude=0.73, phase=1.2, offset=0.4)
                    _, estimated, residual = estimate_frequency(t, p)
                    self.assertLess(abs(estimated-f), 1e-6)
                    self.assertLess(residual, 1e-9)

    def test_six_modes(self):
        for mode in MODES:
            for h in STEPS:
                with self.subTest(mode=mode, h=h):
                    dt = CFL*h/(C*np.sqrt(3))
                    f = fdtd_frequency(LENGTHS, mode, h, dt, C)
                    t, p = synthetic_signal(f, dt)
                    _, estimated, _ = estimate_frequency(t, p)
                    self.assertLess(abs(estimated-f), 1e-6)

    def test_constant_signal(self):
        with self.assertRaises(ValueError):
            estimate_frequency(np.arange(100)*0.001, np.ones(100))

    def test_relative_error(self):
        self.assertAlmostEqual(relative_error(99, 100), 1.0)
        with self.assertRaises(ValueError):
            relative_error(1, 0)

    def test_noise(self):
        f=34.317
        t,p=synthetic_signal(f, 0.0001)
        p += np.random.default_rng(42).normal(0, 0.01, size=len(p))
        _, estimated, _ = estimate_frequency(t,p)
        self.assertLess(abs(estimated-f), 0.01)


if __name__ == '__main__':
    unittest.main()
