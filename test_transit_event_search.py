import unittest

import numpy as np

from transit_event_search import pair_dip_events, search_dip_events


class TransitEventSearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261030)
        self.time = np.arange(0, 27, 2 / (24 * 60), dtype=float)
        self.flux = 1 + rng.normal(0, 2e-4, len(self.time))
        self.flux_err = np.full(len(self.time), 2e-4)

    def inject(self, centers, duration=0.12, depth=0.003):
        flux = self.flux.copy()
        for center in centers:
            inside = np.abs(self.time - center) <= duration / 2
            flux[inside] -= depth
        return flux

    def test_recovers_one_injected_event_without_assigning_period(self):
        events = search_dip_events(self.time, self.inject([8.0]), self.flux_err,
                                   min_snr=6.0)
        self.assertTrue(events)
        best = max(events, key=lambda event: event["snr"])
        self.assertAlmostEqual(best["mid_time_btjd"], 8.0, delta=0.08)
        self.assertGreater(best["snr"], 6.0)
        self.assertEqual(pair_dip_events(events), [])

    def test_pairs_two_consistent_injected_events_and_reports_aliases(self):
        events = search_dip_events(self.time, self.inject([5.0, 13.0]), self.flux_err,
                                   min_snr=6.0)
        pairs = pair_dip_events(events)
        self.assertTrue(pairs)
        pair = min(pairs, key=lambda item: abs(item["separation_days"] - 8.0))
        self.assertAlmostEqual(pair["separation_days"], 8.0, delta=0.1)
        self.assertTrue(any(abs(period - 8.0) < 0.1 for period in pair["period_aliases_days"]))

    def test_pair_separation_longer_than_max_period_keeps_integer_aliases(self):
        template = {"duration_days": 0.1, "depth": 0.003,
                    "depth_err": 0.0001, "snr": 10.0}
        events = [dict(template, mid_time_btjd=10.0),
                  dict(template, mid_time_btjd=210.0)]
        pairs = pair_dip_events(events, max_period=100.0, min_period=0.5)
        self.assertEqual(len(pairs), 1)
        self.assertIn(100.0, pairs[0]["period_aliases_days"])
        self.assertIn(50.0, pairs[0]["period_aliases_days"])


if __name__ == "__main__":
    unittest.main()
