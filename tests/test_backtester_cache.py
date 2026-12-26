import pandas as pd

from crypto_portfolio_tracker.rebalancing_backtester import RebalancingBacktester


def test_backtest_cache_round_trips_via_csv(tmp_path, monkeypatch):
    index = pd.date_range("2024-01-01", periods=5, freq="D")
    source = pd.DataFrame(
        {
            "Open": [1.0, 2.0, 3.0, 4.0, 5.0],
            "High": [1.0, 2.0, 3.0, 4.0, 5.0],
            "Low": [1.0, 2.0, 3.0, 4.0, 5.0],
            "Close": [1.0, 2.0, 3.0, 4.0, 5.0],
            "Volume": [10.0, 20.0, 30.0, 40.0, 50.0],
        },
        index=index,
    )
    config = {"cache": {"path": str(tmp_path)}}

    monkeypatch.setattr(
        "crypto_portfolio_tracker.rebalancing_backtester.yf.download",
        lambda *args, **kwargs: source.copy(),
    )
    first = RebalancingBacktester(config)
    assert first._fetch_and_prepare_data(["BTC"], "1mo") is True
    csv_files = list((tmp_path / "backtest_data").glob("*.csv"))
    assert len(csv_files) == 1
    assert not list((tmp_path / "backtest_data").glob("*.pkl"))

    def fail_download(*args, **kwargs):
        raise AssertionError("cache miss")

    monkeypatch.setattr(
        "crypto_portfolio_tracker.rebalancing_backtester.yf.download", fail_download
    )
    second = RebalancingBacktester(config)
    assert second._fetch_and_prepare_data(["BTC"], "1mo") is True
    assert list(second.data.columns) == [
        "BTC_Open",
        "BTC_High",
        "BTC_Low",
        "BTC_Close",
        "BTC_Volume",
    ]
    assert len(second.data) == 5
    assert isinstance(second.data.index, pd.DatetimeIndex)
