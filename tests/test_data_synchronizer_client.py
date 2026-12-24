import time
from unittest.mock import MagicMock, Mock

import pytest

from crypto_portfolio_tracker.data_synchronizer import DataSynchronizer


def _make_sync():
    sync = DataSynchronizer.__new__(DataSynchronizer)
    sync.logger = Mock()
    return sync


def test_sync_binance_client_time_sets_timestamp_offset():
    sync = _make_sync()
    client = MagicMock()
    client.timestamp_offset = 0
    client.get_server_time.return_value = {"serverTime": int(time.time() * 1000) + 5000}

    sync._sync_binance_client_time(client, context="test")

    assert 4900 <= client.timestamp_offset <= 5100


def test_init_binance_client_sets_python_binance_recv_window(monkeypatch):
    sync = _make_sync()
    sync.config = {"apis": {"binance": {"timeout": 60, "recv_window": 20000}}}
    sync.config_manager = MagicMock()
    sync.config_manager.is_testnet_mode = False
    sync.config_manager.get_binance_keys.return_value = {
        "api_key": "key",
        "api_secret": "secret",
    }
    client = MagicMock()
    client.REQUEST_RECVWINDOW = 10000
    client.get_server_time.return_value = {"serverTime": int(time.time() * 1000)}
    monkeypatch.setattr(
        "crypto_portfolio_tracker.data_synchronizer.Client",
        lambda *args, **kwargs: client,
    )

    result = sync._init_binance_client()

    assert result is client
    assert client.REQUEST_RECVWINDOW == 20000
    client.ping.assert_called_once()


@pytest.mark.asyncio
async def test_sync_data_without_fetcher_returns_false():
    sync = _make_sync()
    sync.offline_mode = False
    sync.fetcher = None

    assert await sync.sync_data() is False
