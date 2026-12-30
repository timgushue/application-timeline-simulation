import copy
import unittest
from pathlib import Path

import numpy as np

from simulation import Lognormal, load_config, simulate

CONFIG = load_config(Path(__file__).with_name("config.example.json"))


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = simulate(CONFIG)

    def test_baseline(self):
        # Statistical regression for the revised 4–8 month planning range
        # (P10–P90) under the existing intervention and route policy.
        expected = {
            "transcription": 0.971872,
            "origin_passport": 0.204968,
            "destination_passport": 0.433504,
            "either_passport": 0.638472,
            "passport_pending": 0.361528,
        }
        probabilities = self.baseline.probabilities(CONFIG["timeline"]["planning_deadline_day"])
        for name, value in expected.items():
            self.assertAlmostEqual(probabilities[name], value, delta=0.004, msg=name)

    def test_pending_condition(self):
        self.assertTrue(np.all(self.baseline.transcription > CONFIG["timeline"]["as_of_day"]))

    def test_routes_are_exclusive_and_ordered(self):
        result = self.baseline
        self.assertTrue(np.all(np.isfinite(result.origin_passport) ^
                               np.isfinite(result.destination_passport)))
        self.assertTrue(np.all(result.origin_passport[np.isfinite(result.origin_passport)]
                               <= CONFIG["timeline"]["move_day"]))
        self.assertTrue(np.all(result.destination_passport[np.isfinite(result.destination_passport)]
                               >= CONFIG["timeline"]["registration_day"]))
        self.assertTrue(np.all(result.documents >= result.transcription))
        self.assertTrue(np.all(result.either_passport >= result.documents))

    def test_cdfs(self):
        days = np.arange(500)
        curves = self.baseline.curves(days)
        for name in ("transcription", "origin_passport", "destination_passport", "either_passport"):
            self.assertTrue(np.all(np.diff(curves[name]) >= 0), name)
        np.testing.assert_allclose(curves["either_passport"] + curves["passport_pending"], 1)
        self.assertTrue(np.all(curves["either_passport"] <= curves["transcription"]))

    def test_scenario_cdfs(self):
        result = self.baseline
        t = CONFIG["timeline"]
        self.assertTrue(np.all(np.isfinite(result.origin_uncapped)))
        self.assertTrue(np.all(np.isfinite(result.destination_uncapped)))
        self.assertTrue(np.all(result.destination_uncapped >= t["registration_day"]))
        self.assertTrue(np.all(result.origin_uncapped >= result.documents))
        self.assertTrue(np.all(result.destination_uncapped >= result.documents))
        last_day = int(np.ceil(max(result.origin_uncapped.max(), result.destination_uncapped.max())))
        days = np.arange(last_day + 1)
        scenarios = result.scenario_curves(days)
        policy = result.curves(days)
        for key in ("origin_scenario", "destination_scenario"):
            self.assertTrue(np.all(np.diff(scenarios[key]) >= 0), key)
            self.assertEqual(scenarios[key][-1], 1.0)
            self.assertTrue(np.all(scenarios[key] <= policy["transcription"]))
        # The SF CDF matches the move policy until departure, then keeps rising.
        before_departure = days <= t["move_day"]
        np.testing.assert_array_equal(scenarios["origin_scenario"][before_departure],
                                      policy["origin_passport"][before_departure])
        self.assertTrue(np.all(scenarios["destination_scenario"][days < t["registration_day"]] == 0))
        self.assertAlmostEqual(scenarios["origin_scenario"][t["planning_deadline_day"]],
                               0.6909, delta=0.004)
        self.assertAlmostEqual(scenarios["destination_scenario"][t["planning_deadline_day"]],
                               0.6053, delta=0.004)

    def test_known_transcription(self):
        config = copy.deepcopy(CONFIG)
        config["draws"] = 100
        config["timeline"]["known_transcription_day"] = 30
        result = simulate(config)
        np.testing.assert_array_equal(result.transcription, np.full(100, 30))
        np.testing.assert_array_equal(result.either_passport, simulate(config).either_passport)

    def test_lognormal_quantiles(self):
        samples = Lognormal(50, 70).sample(np.random.default_rng(7), 200_000)
        np.testing.assert_allclose(np.quantile(samples, [0.5, 0.75]), [50, 70], rtol=0.01)
        with self.assertRaises(ValueError):
            Lognormal(100, 50)


if __name__ == "__main__":
    unittest.main()
