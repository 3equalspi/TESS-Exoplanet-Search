import unittest
from types import SimpleNamespace

import numpy as np

from search_helpers import bls_pretriage, transit_coverage


def table(values):
    return SimpleNamespace(value=np.asarray(values, dtype=float))


class SearchReviewChangeTests(unittest.TestCase):
    def test_coverage_ignores_years_without_tess_observations(self):
        cadence = 0.02
        time = np.concatenate((np.arange(0, 3, cadence), np.arange(100, 103, cadence)))
        lc = SimpleNamespace(time=table(time))
        result = SimpleNamespace(period=2.0, T0=1.0, duration=0.1)
        fraction, n_observed = transit_coverage(lc, result)
        self.assertEqual(n_observed, 2)
        self.assertAlmostEqual(fraction, 1.0)

    def test_frequency_grid_bls_detects_injected_periodic_signal(self):
        cadence = 30 / (24 * 60)
        time = np.arange(0, 27, cadence)
        rng = np.random.default_rng(41)
        flux = 1.0 + rng.normal(0, 0.001, len(time))
        period, epoch, duration, depth = 2.0, 0.4, 0.12, 0.01
        phase = ((time - epoch + period / 2) % period) - period / 2
        flux[np.abs(phase) < duration / 2] -= depth
        lc = SimpleNamespace(time=table(time), flux=table(flux),
                             flux_err=table(np.full(len(time), 0.001)))
        passed, score, best_period = bls_pretriage(
            lc, 0.5, 20.0, np.linspace(0.02, 0.3, 8), np.linspace(0.1, 0.8, 8))
        self.assertTrue(passed)
        self.assertGreater(score, 5.0)
        self.assertLess(abs(best_period - period), 0.03)

    def test_long_duration_band_is_searched(self):
        cadence = 30 / (24 * 60)
        time = np.arange(0, 27, cadence)
        rng = np.random.default_rng(42)
        flux = 1.0 + rng.normal(0, 0.001, len(time))
        period, epoch, duration, depth = 5.0, 0.7, 0.5, 0.02
        phase = ((time - epoch + period / 2) % period) - period / 2
        flux[np.abs(phase) < duration / 2] -= depth
        lc = SimpleNamespace(time=table(time), flux=table(flux),
                             flux_err=table(np.full(len(time), 0.001)))
        passed, score, best_period = bls_pretriage(
            lc, 0.5, 20.0, np.linspace(0.02, 0.3, 8), np.linspace(0.1, 0.8, 8))
        self.assertTrue(passed)
        self.assertGreater(score, 5.0)
        self.assertLess(abs(best_period - period), 0.1)


if __name__ == "__main__":
    unittest.main()
