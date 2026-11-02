"""POST /api/strategy/backtest/save-default: promote a run to live defaults.

The backtest window and starting capital are run-specific and must not leak
into the live config. The secret-preserving save is shared with the other
write routes and is pinned here as well.
"""

import pytest
from fastapi.testclient import TestClient

from api.main import app

PAYLOAD = {
    "allocation": {"btc": 0.6, "eth": 0.4},
    "frequency": "monthly",
    "majors_drift": 4.5,
    "alts_drift": 5.5,
    "majors_sell": 0.6,
    "majors_buy": 0.8,
    "alts_sell": 0.7,
    "alts_buy": 1.1,
    "suppress_bear": False,
}


def _cm(mock_read_context):
    cm = mock_read_context.config_manager
    # Real dicts: the route does item assignment the endpoint's Mock cannot do.
    cm.config = {
        "apis": {"coingecko": {}},
        "target_allocation": {"BTC": 1.0},
        "rebalance_technical": {
            "market_regime_rules": {"suppress_buys_in_bear": True, "other_rule": 7},
            "majors": {"extra_majors_key": "keep"},
            "alts": {"extra_alts_key": "keep"},
        },
        "automation": {"rebalancing": {"frequency": "weekly"}},
    }
    cm.main_api_keys = {"api_key": "SECRET"}
    return cm


def test_backtest_get_exposes_the_live_defaults(
    mock_read_context, tmp_path, monkeypatch
):
    """The advanced form opens on these values, not hardcoded defaults."""
    cm = _cm(mock_read_context)
    cm.config["rebalance_technical"] = {
        "market_regime_rules": {"suppress_buys_in_bear": False},
        "majors": {
            "allocation_drift_threshold_pct": 7.0,
            "sell_percentage_multiplier": 0.9,
            "buy_amount_multiplier": 1.1,
        },
        "alts": {
            "allocation_drift_threshold_pct": 8.0,
            "sell_percentage_multiplier": 0.8,
            "buy_amount_multiplier": 1.2,
        },
    }
    monkeypatch.chdir(tmp_path)

    body = TestClient(app).get("/api/strategy/backtest").json()

    assert body["defaults"] == {
        "majors_drift": 7.0,
        "alts_drift": 8.0,
        "majors_sell": 0.9,
        "majors_buy": 1.1,
        "alts_sell": 0.8,
        "alts_buy": 1.2,
        "suppress_bear": False,
    }


def test_saves_allocation_parameters_and_frequency(mock_read_context):
    cm = _cm(mock_read_context)

    body = (
        TestClient(app).post("/api/strategy/backtest/save-default", json=PAYLOAD).json()
    )

    assert body["saved"] is True
    assert body["target_allocation"] == {"BTC": 0.6, "ETH": 0.4}
    assert body["frequency"] == "monthly"
    assert (
        body["rebalance_technical"]["majors"]["allocation_drift_threshold_pct"] == 4.5
    )
    assert body["rebalance_technical"]["alts"]["buy_amount_multiplier"] == 1.1
    assert cm.config["target_allocation"] == {"BTC": 0.6, "ETH": 0.4}
    assert cm.config["automation"]["rebalancing"]["frequency"] == "monthly"
    cm.save_config.assert_called_once()


def test_preserves_unmodelled_rebalance_keys(mock_read_context):
    """A save must not erase settings this endpoint does not manage."""
    cm = _cm(mock_read_context)

    TestClient(app).post("/api/strategy/backtest/save-default", json=PAYLOAD)

    rebalance = cm.config["rebalance_technical"]
    assert rebalance["market_regime_rules"]["other_rule"] == 7
    assert rebalance["majors"]["extra_majors_key"] == "keep"
    assert rebalance["alts"]["extra_alts_key"] == "keep"


def test_restores_secrets_stripped_by_save_config(mock_read_context):
    cm = _cm(mock_read_context)

    TestClient(app).post("/api/strategy/backtest/save-default", json=PAYLOAD)

    assert cm.config["main_api_keys"] == {"api_key": "SECRET"}
    assert "coingecko" in cm.config["apis"]


def test_omitted_allocation_keeps_the_current_targets(mock_read_context):
    cm = _cm(mock_read_context)
    payload = {**PAYLOAD}
    payload.pop("allocation")

    body = (
        TestClient(app).post("/api/strategy/backtest/save-default", json=payload).json()
    )

    assert body["target_allocation"] == {"BTC": 1.0}
    assert cm.config["target_allocation"] == {"BTC": 1.0}


def test_rejects_allocation_that_does_not_sum_to_one(mock_read_context):
    cm = _cm(mock_read_context)

    resp = TestClient(app).post(
        "/api/strategy/backtest/save-default",
        json={**PAYLOAD, "allocation": {"BTC": 0.5}},
    )

    assert resp.status_code == 422
    cm.save_config.assert_not_called()


def test_rejects_weight_outside_zero_to_one(mock_read_context):
    cm = _cm(mock_read_context)

    resp = TestClient(app).post(
        "/api/strategy/backtest/save-default",
        json={**PAYLOAD, "allocation": {"BTC": 1.2, "ETH": -0.2}},
    )

    assert resp.status_code == 422
    cm.save_config.assert_not_called()


def test_rejects_blank_symbol(mock_read_context):
    cm = _cm(mock_read_context)

    resp = TestClient(app).post(
        "/api/strategy/backtest/save-default",
        json={**PAYLOAD, "allocation": {" ": 1.0}},
    )

    assert resp.status_code == 422
    cm.save_config.assert_not_called()


def test_rejects_unknown_frequency(mock_read_context):
    cm = _cm(mock_read_context)

    resp = TestClient(app).post(
        "/api/strategy/backtest/save-default",
        json={**PAYLOAD, "frequency": "hourly"},
    )

    assert resp.status_code == 422
    cm.save_config.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("majors_drift", 0.5),
        ("alts_drift", 21),
        ("majors_sell", 0.05),
        ("alts_buy", 2.5),
    ],
)
def test_rejects_out_of_range_parameters(mock_read_context, field, value):
    cm = _cm(mock_read_context)

    resp = TestClient(app).post(
        "/api/strategy/backtest/save-default",
        json={**PAYLOAD, field: value},
    )

    assert resp.status_code == 422
    cm.save_config.assert_not_called()
