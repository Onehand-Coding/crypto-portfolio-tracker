"""Unmatched FIFO sells are treated as zero-basis reward quantity.

Simple Earn rewards compound inside Earn and have no transaction row. When a
later sale exceeds the known purchased lots, the excess is reward quantity:
it must not carry a negative quantity into the denominator of later buys.
"""

import pandas as pd
import pytest

from crypto_portfolio_tracker.utils import calculate_fifo_cost_basis


def test_unmatched_sell_does_not_inflate_later_lot_cost():
    df = pd.DataFrame(
        [
            {
                "timestamp": "2025-01-01",
                "type": "BUY",
                "quantity": 1.0,
                "price_usd": 100.0,
                "fee_usd": 0.0,
                "source": "Binance Trade",
                "symbol": "SOL",
            },
            {
                "timestamp": "2025-02-01",
                "type": "SELL",
                "quantity": 1.01,
                "price_usd": 200.0,
                "fee_usd": 0.0,
                "source": "Binance Trade",
                "symbol": "SOL",
            },
            {
                "timestamp": "2025-03-01",
                "type": "BUY",
                "quantity": 1.0,
                "price_usd": 50.0,
                "fee_usd": 0.0,
                "source": "Binance Trade",
                "symbol": "SOL",
            },
        ]
    )

    quantity, average_cost = calculate_fifo_cost_basis(df)

    assert quantity == pytest.approx(1.0)
    assert average_cost == pytest.approx(50.0)
