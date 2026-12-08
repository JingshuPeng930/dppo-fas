"""CPU-only checks: python -m unittest discover -s tests -p test_failure_metrics.py"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from util.fas import FailureAwareSampler, episode_failure


class FailureMetricTests(unittest.TestCase):
    def test_binary_matches_legacy_sampling(self):
        successes = [True, False, True, False]
        legacy, severity = FailureAwareSampler(3), FailureAwareSampler(3)
        for outcomes in (successes, successes[::-1]):
            expected = legacy.update([0, 0, 1, 1], outcomes)
            actual = severity.update([0, 0, 1, 1], failures=episode_failure(outcomes, [], []))
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(severity.probs(), legacy.probs())

    def test_survival_distinguishes_early_and_late_failures(self):
        failure = episode_failure([False] * 5, [], [0, 20, 280, 300, 1000],
                                  metric="survival_shortfall", horizon=300)
        np.testing.assert_allclose(failure, [1, 280 / 300, 20 / 300, 0, 0])
        sampler = FailureAwareSampler(5, beta=0.9)
        sampler.update(range(5), failures=failure)
        p = sampler.probs()
        self.assertTrue(p[0] > p[1] > p[2] > p[3] == p[4])
        self.assertAlmostEqual(p.sum(), 1)

    def test_return_shortfall_clips_and_uses_fixed_scale(self):
        kwargs = dict(metric="return_shortfall", return_target=4000, return_scale=2000)
        np.testing.assert_allclose(episode_failure([], [-1000, 2000, 3000, 4000, 5000], [], **kwargs),
                                   [1, 1, .5, 0, 0])
        # Batch composition must not change an episode's severity.
        np.testing.assert_array_equal(episode_failure([], [3000], [], **kwargs), [.5])

    def test_continuous_batch_ema_and_checkpoint(self):
        sampler = FailureAwareSampler(3, ema_rate=.25)
        batch = sampler.update([0, 0, 1], failures=[1, .5, .25])
        np.testing.assert_allclose(batch[:2], [.75, .25])
        self.assertTrue(np.isnan(batch[2]))
        sampler.update([0], failures=[0])
        self.assertAlmostEqual(sampler.scores[0], .75 * .75)
        restored = FailureAwareSampler(3)
        restored.load_state_dict(sampler.state_dict())
        np.testing.assert_array_equal(restored.probs(), sampler.probs())
        before = restored.scores.copy()
        self.assertTrue(np.isnan(restored.update([], failures=[])).all())
        np.testing.assert_array_equal(restored.scores, before)

    def test_uniform_stays_uniform_with_continuous_severity(self):
        sampler = FailureAwareSampler(3, beta=0)
        sampler.update([0, 1, 2], failures=[1, .5, 0])
        np.testing.assert_array_equal(sampler.probs(), np.full(3, 1 / 3))

    def test_invalid_metric_configuration(self):
        for kwargs in [
            dict(metric="unknown"),
            dict(metric="survival_shortfall"),
            dict(metric="survival_shortfall", horizon=0),
            dict(metric="survival_shortfall", horizon=float("nan")),
            dict(metric="return_shortfall"),
            dict(metric="return_shortfall", return_target=4000, return_scale=-1),
            dict(metric="return_shortfall", return_target=float("inf"), return_scale=1),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                episode_failure([], [], [], **kwargs)

    def test_invalid_sampler_input_rejected_before_update(self):
        for kwargs in [
            dict(failures=[-0.1]), dict(failures=[1.1]),
            dict(failures=[float("nan")]), dict(failures=[float("inf")]),
            dict(failures=[]), {}, dict(successes=[True], failures=[0]),
        ]:
            sampler = FailureAwareSampler(1)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                sampler.update([0], **kwargs)
            np.testing.assert_array_equal(sampler.n_observed, [0])

    def test_invalid_episode_data(self):
        with self.assertRaises(ValueError):
            episode_failure([], [], [-1], metric="survival_shortfall", horizon=300)
        with self.assertRaises(ValueError):
            episode_failure([], [float("nan")], [], metric="return_shortfall",
                            return_target=4000, return_scale=4000)
        with self.assertRaises(ValueError):
            episode_failure([.5], [], [])


if __name__ == "__main__":
    unittest.main()
