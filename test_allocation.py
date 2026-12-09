import unittest

import numpy as np
import pandas as pd

from allocation import LIMITED_ACTIONS, band_weight, empirical_model, fit_policies, make_weekly_market, metrics, policy_weight, replay, training_sample


class AllocationTests(unittest.TestCase):
    def test_rebalance_then_hold_uses_drift_and_debits_fee_once(self):
        dates = pd.bdate_range("2020-01-01", periods=5)
        prices = pd.DataFrame({"SPY": [100, 110, 120, 130, 150], "IEF": [100, 100, 100, 100, 100]}, index=dates)
        test = pd.DataFrame({
            "start": dates[[0, 2]], "end": dates[[2, 4]], "signal": dates[[0, 1]],
            "start_idx": [0, 2], "end_idx": [2, 4], "fold": [2020, 2020], "market": [0, 0],
        })
        daily, trades = replay(prices, test, lambda day, weight: 0.75 if day.start_idx == 0 else weight, 10)
        expected = (1 - 0.001 * 0.25) * (0.75 * 1.5 + 0.25)
        self.assertAlmostEqual(daily.nav.iloc[-1], expected)
        self.assertAlmostEqual(trades.prior_spy_weight.iloc[1], 0.75 * 1.2 / (0.75 * 1.2 + 0.25))
        np.testing.assert_allclose(trades.fee_fraction, [0.00025, 0])
        self.assertAlmostEqual(np.prod(1 + daily.net_return), expected)
        result = metrics(daily, trades)
        self.assertAlmostEqual(result["gross_log_annual"] * len(daily) / 252, np.log(1.375))

    def test_features_do_not_see_execution_close_and_training_cuts_off(self):
        prices = pd.DataFrame({"SPY": np.linspace(100, 500, 2700), "IEF": np.linspace(100, 104, 2700)},
                              index=pd.bdate_range("2004-01-01", periods=2700))
        before = make_weekly_market(prices).periods
        execution = before.start.iloc[480]
        changed = prices.copy()
        changed.loc[execution:, "SPY"] *= 0.2
        after = make_weekly_market(changed).periods
        pd.testing.assert_frame_equal(before.loc[:480, ["signal", "market", "minvar"]], after.loc[:480, ["signal", "market", "minvar"]])
        self.assertNotEqual(before.spy_gross.iloc[479], after.spy_gross.iloc[479])
        cutoff = before.signal.iloc[480]
        sample, available = training_sample(before, cutoff, 0, 2013)
        self.assertLessEqual(available.end.max(), cutoff)
        self.assertLess(sample.end.max(), execution)

    def test_fitted_q_on_analytic_constant_return_market(self):
        sample = pd.DataFrame({"market": [0, 0], "next_market": [0, 0], "spy_gross": [1.01, 1.01], "ief_gross": [1.0, 1.0]})
        rewards, transition = empirical_model(sample, (0,))
        np.testing.assert_allclose(transition.sum(axis=1), 1.0)
        one, multi, _ = fit_policies(sample, (0,))
        np.testing.assert_array_equal(one, rewards)
        self.assertAlmostEqual(multi[0, 0, -1, -1], np.log(1.01) / 0.05, places=7)
        self.assertEqual(policy_weight(multi[0], 0, 0.5), 1.0)

    def test_relative_actions_respect_both_allocation_and_rebalance_limits(self):
        holdings = np.array([0, 0.03, 0.5, 0.97, 1])
        targets = LIMITED_ACTIONS.targets(holdings)
        np.testing.assert_allclose(targets[:, 0], holdings)
        self.assertTrue((np.abs(targets - holdings[:, None]) <= 0.10 + 1e-12).all())
        self.assertTrue(((targets >= 0) & (targets <= 1)).all())
        np.testing.assert_allclose(targets[2], [0.50, 0.40, 0.45, 0.55, 0.60])

    def test_band_rule_trades_to_nearest_boundary(self):
        self.assertEqual(band_weight(0.38), 0.45)
        self.assertEqual(band_weight(0.49), 0.49)
        self.assertEqual(band_weight(0.62), 0.55)

    def test_limited_multiperiod_policy_can_trade_ahead_of_favorable_regime(self):
        sample = pd.DataFrame({
            "market": np.repeat([0, 1], 100), "next_market": 1,
            "spy_gross": np.repeat([0.995, 1.04], 100), "ief_gross": 1.0,
        })
        one, multi, _ = fit_policies(sample, (10,), action_set=LIMITED_ACTIONS)
        self.assertAlmostEqual(policy_weight(one[0], 0, 0.5, LIMITED_ACTIONS), 0.4)
        self.assertAlmostEqual(policy_weight(multi[0], 0, 0.5, LIMITED_ACTIONS), 0.6)


if __name__ == "__main__":
    unittest.main()
