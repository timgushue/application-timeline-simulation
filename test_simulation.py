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
        # Statistical regression against the prior accepted planning model:
        # same distributions with a different seeded random-number generator.
        expected = {
            "transcription": 0.965792,
            "origin_passport": 0.273512,
            "destination_passport": 0.359672,
            "either_passport": 0.633184,
            "passport_pending": 0.366816,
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
