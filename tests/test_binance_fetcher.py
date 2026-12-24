import time
from unittest.mock import MagicMock

import pytest

from crypto_portfolio_tracker.binance_fetcher import BinanceFetcher
from crypto_portfolio_tracker.symbol_mapper import SymbolMapper


@pytest.fixture
def mock_binance_client():
    """Provides a mock binance client."""
    client = MagicMock()
    # Configure the mock to return a sample trade for BTCUSDT
    mock_trade_data = [
        {
            "symbol": "BTCUSDT",
            "id": 123,
            "time": 1620000000000,
            "isBuyer": True,
            "qty": "0.1",
            "price": "50000.0",
            "commission": "0.0001",
            "commissionAsset": "BNB",
        }
    ]

    # Use a side effect to only return data when asked for BTCUSDT
    def get_trades_side_effect(symbol, **kwargs):
        if symbol == "BTCUSDT":
            return mock_trade_data
        return []

    client.get_my_trades.side_effect = get_trades_side_effect
    return client


@pytest.fixture
def mock_symbol_mapper():
    """Provides a mock symbol mapper."""
    mapper = MagicMock(spec=SymbolMapper)
    mapper.normalize_symbol.side_effect = lambda s: s.upper()
    return mapper


def test_fetch_binance_transactions_returns_raw_data(
    mock_binance_client, mock_symbol_mapper
):
    """
    Tests that the fetcher correctly calls the client and shapes the raw transaction data.
    """
    # 1. Arrange
    config = {
        "portfolio": {"crypto_quotes": ["USDT"], "stablecoin_symbols": ["USDT"]},
        "target_allocation": {"BTC": 1.0, "USDT": 1.0},
    }
    fetcher = BinanceFetcher(
        client=mock_binance_client, symbol_mapper=mock_symbol_mapper, config=config
    )

    # 2. Act
    raw_transactions = fetcher.fetch_binance_transactions(
        source_name="Binance Trade", days_back=1
    )

    # 3. Assert
    assert len(raw_transactions) > 0

    tx_btc = raw_transactions[0]
    assert tx_btc["tx_type"] == "TRADE"
    assert tx_btc["source"] == "Binance Trade"
    assert tx_btc["raw_data"]["price"] == 50000.0


def _staking_fetcher(client, mock_symbol_mapper):
    config = {
        "target_allocation": {"BTC": 0.5, "ETH": 0.3, "SOL": 0.2},
    }
    return BinanceFetcher(
        client=client, symbol_mapper=mock_symbol_mapper, config=config
    )


def test_fetch_staking_history_parses_dict_rows_and_skips_us_only_endpoint(
    mock_symbol_mapper,
):
    """Staking endpoints return {rows: [...]}, and the US endpoint must be skipped."""
    client = MagicMock()
    client.tld = "com"
    client.margin_v1_get_eth_staking_eth_history_staking_history.return_value = {
        "total": 1,
        "rows": [{"time": 1760000000000, "amount": "0.25", "txnId": "eth-sub-1"}],
    }
    client.margin_v1_get_eth_staking_eth_history_redemption_history.return_value = {
        "total": 0,
        "rows": [],
    }
    client.margin_v1_get_eth_staking_eth_history_wbeth_rewards_history.return_value = {
        "total": 0,
        "estRewardsInETH": "0",
        "rows": [],
    }
    client.margin_v1_get_sol_staking_sol_history_staking_history.return_value = {
        "total": 0,
        "rows": [],
    }
    client.margin_v1_get_sol_staking_sol_history_redemption_history.return_value = {
        "total": 0,
        "rows": [],
    }
    client.margin_v1_get_sol_staking_sol_history_boost_rewards_history.return_value = {
        "total": 0,
    }
    fetcher = _staking_fetcher(client, mock_symbol_mapper)

    txs = fetcher.fetch_staking_history(
        source_name="Binance Staking", days_back=30, latest_known_ts_map={}
    )

    assert len(txs) == 1
    assert txs[0]["tx_type"] == "STAKING_SUBSCRIBE"
    assert txs[0]["source"] == "Binance Staking Subscription"
    assert txs[0]["raw_data"] == {"symbol": "ETH", "quantity": 0.25}
    assert txs[0]["transaction_hash"] == "eth-sub-1"
    assert fetcher._sync_fetch_failed is False
    client.get_staking_rewards_history_us.assert_not_called()


def test_general_staking_rewards_parses_rows_on_us_client(mock_symbol_mapper):
    """On a US client the US-only endpoint is called and its rows parsed."""
    client = MagicMock()
    client.tld = "us"
    client.get_staking_rewards_history_us.return_value = {
        "rows": [
            {"time": 1760000000000, "asset": "ETH", "amount": "0.01", "txnId": "r1"}
        ],
    }
    fetcher = _staking_fetcher(client, mock_symbol_mapper)

    txs = fetcher._fetch_general_staking_rewards(0, 1000)

    assert len(txs) == 1
    assert txs[0]["tx_type"] == "STAKING_INTEREST"
    assert txs[0]["raw_data"] == {"symbol": "ETH", "quantity": 0.01}
    assert fetcher._sync_fetch_failed is False


def test_resync_time_updates_python_binance_timestamp_offset(mock_symbol_mapper):
    """Python-binance reads timestamp_offset, not _server_time_offset."""
    client = MagicMock()
    client.timestamp_offset = 0
    server_ms = int(time.time() * 1000) + 5000
    client.get_server_time.return_value = {"serverTime": server_ms}
    fetcher = _staking_fetcher(client, mock_symbol_mapper)

    fetcher._resync_time()

    assert 4900 <= client.timestamp_offset <= 5100
