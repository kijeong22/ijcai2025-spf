import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtest import Backtest
from utils.data_base import DataLoadBase


class DailyBacktestTest(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2020-01-01", periods=12)
        self.prices = {
            "A": [100, 100, 100, 110, 110, 110, 110, 137.5, 130, 120, 115, 110],
            "B": [100, 100, 100, 100, 80, 80, 80, 80, 81, 82, 83, 84],
        }

    def load(self, horizon, repeated_quote=False):
        panel = {}
        for ticker, prices in self.prices.items():
            close = pd.Series(prices, index=self.dates, dtype=float)
            panel[ticker] = pd.DataFrame(dict(close=close, open=close, high=close, low=close,
                                              volume=1000 + np.arange(len(close))))
        if repeated_quote:
            panel["B"].iloc[3] = panel["B"].iloc[2]

        loader = DataLoadBase({"data": {
            "symbols": list(self.prices), "history_window": 1, "data_path": ".",
            "indicators": {"ohlcv_ratio": {"period": 1}, "trend_return": {}},
            "target_col": "trend_return", "include_target": False,
            "n_step_ahead": horizon, "outlier_threshold": 20,
        }})
        with patch("utils.data_base.load_data_baseline", return_value=panel):
            _, actual = loader.gen_backtest_data(self.dates[2], self.dates[6])
        return actual

    def test_daily_rebalancing_with_five_day_forecasts(self):
        actual = self.load(5)
        dates = self.dates[2:7]
        for ticker, frame in actual.items():
            prices = pd.Series(self.prices[ticker], index=self.dates)
            np.testing.assert_allclose(frame["trend_return"], (prices.shift(-5) / prices - 1).loc[dates])
            np.testing.assert_allclose(frame["next_session_return"], (prices.shift(-1) / prices - 1).loc[dates])

        predictions = pd.DataFrame({"A": [1, 0, 1, 1, 1], "B": [0, 1, 0, 0, 0]}, index=dates)
        backtest = Backtest(top_k=1)
        report = backtest.backtesting(predictions, actual)
        daily = [0.10, -0.20, 0, 0, 0.25]
        np.testing.assert_allclose(backtest.sharpe_li, daily)
        self.assertAlmostEqual(report["Return"], 1.1 * 0.8 * 1.25 - 1)
        self.assertAlmostEqual(report["MDD"], 0.2)
        self.assertAlmostEqual(report["SR"], np.mean(daily) / np.std(daily) * 15.87)

    def test_identical_quotes_on_distinct_sessions(self):
        actual = self.load(5, repeated_quote=True)
        self.assertAlmostEqual(actual["B"].loc[self.dates[2], "next_session_return"], 0)
        self.assertAlmostEqual(actual["B"].loc[self.dates[3], "next_session_return"], -0.2)

    def test_missing_selected_quote(self):
        self.prices["B"][4] = np.nan
        actual = self.load(5)
        predictions = pd.DataFrame({"A": 0, "B": 1}, index=self.dates[2:7])
        with self.assertRaisesRegex(ValueError, "Missing next-session return"):
            Backtest(top_k=1).backtesting(predictions, actual)


if __name__ == "__main__":
    unittest.main()
