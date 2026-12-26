"""
Tests for portfolio analyzer operations.
"""

from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest

from crypto_portfolio_tracker.portfolio_analyzer import PortfolioAnalyzer


class TestPortfolioAnalyzer:
    """Test suite for PortfolioAnalyzer."""

    def test_calculate_total_invested_capital(self):
        """Test total invested capital calculation in PortfolioAnalyzer."""
        # Create a mock database manager
        mock_db_manager = Mock()

        # Mock the get_invested_capital_transactions method to return test data
        mock_db_manager.get_invested_capital_transactions.return_value = pd.DataFrame(
            [
                {
                    "source": "Binance P2P Buy",
                    "type": "BUY",
                    "quantity": 0.1,
                    "price_usd": 50000.0,
                },
                {
                    "source": "Binance P2P Buy",
                    "type": "BUY",
                    "quantity": 0.5,
                    "price_usd": 2000.0,
                },
                {
                    "source": None,
                    "type": "WITHDRAWAL",
                    "quantity": 1.0,
                    "price_usd": 3000.0,
                },
            ]
        )

        # Create a PortfolioAnalyzer instance with the mock
        config = {}
        analyzer = PortfolioAnalyzer(config=config, db_manager=mock_db_manager)

        # Calculate total invested capital
        total = analyzer.calculate_total_invested_capital()

        # Expected calculation:
        # P2P Buys: (0.1 * 50000) + (0.5 * 2000) = 5000 + 1000 = 6000
        # Withdrawals: (1.0 * 3000) = 3000
        # Net: 6000 - 3000 = 3000
        assert total == 3000.0

    def test_calculate_total_invested_capital_empty_transactions(self):
        """Test total invested capital calculation with no transactions."""
        # Create a mock database manager
        mock_db_manager = Mock()

        # Mock the get_invested_capital_transactions method to return empty DataFrame
        mock_db_manager.get_invested_capital_transactions.return_value = pd.DataFrame()

        # Create a PortfolioAnalyzer instance with the mock
        config = {}
        analyzer = PortfolioAnalyzer(config=config, db_manager=mock_db_manager)

        # Calculate total invested capital
        total = analyzer.calculate_total_invested_capital()

        # Should be 0 when no transactions
        assert total == 0.0

    def test_calculate_total_invested_capital_only_p2p_buys(self):
        """Test total invested capital calculation with only P2P buys."""
        # Create a mock database manager
        mock_db_manager = Mock()

        # Mock the get_invested_capital_transactions method to return only P2P buys
        mock_db_manager.get_invested_capital_transactions.return_value = pd.DataFrame(
            [
                {
                    "source": "Binance P2P Buy",
                    "type": "BUY",
                    "quantity": 0.1,
                    "price_usd": 50000.0,
                },
                {
                    "source": "Binance P2P Buy",
                    "type": "BUY",
                    "quantity": 0.5,
                    "price_usd": 2000.0,
                },
            ]
        )

        # Create a PortfolioAnalyzer instance with the mock
        config = {}
        analyzer = PortfolioAnalyzer(config=config, db_manager=mock_db_manager)

        # Calculate total invested capital
        total = analyzer.calculate_total_invested_capital()

        # Expected calculation:
        # P2P Buys: (0.1 * 50000) + (0.5 * 2000) = 5000 + 1000 = 6000
        # No withdrawals
        # Net: 6000
        assert total == 6000.0

    def test_calculate_total_invested_capital_only_withdrawals(self):
        """Test total invested capital calculation with only withdrawals."""
        # Create a mock database manager
        mock_db_manager = Mock()

        # Mock the get_invested_capital_transactions method to return only withdrawals
        mock_db_manager.get_invested_capital_transactions.return_value = pd.DataFrame(
            [
                {
                    "source": None,
                    "type": "WITHDRAWAL",
                    "quantity": 1.0,
                    "price_usd": 3000.0,
                },
                {
                    "source": None,
                    "type": "WITHDRAWAL",
                    "quantity": 0.5,
                    "price_usd": 2000.0,
                },
            ]
        )

        # Create a PortfolioAnalyzer instance with the mock
        config = {}
        analyzer = PortfolioAnalyzer(config=config, db_manager=mock_db_manager)

        # Calculate total invested capital
        total = analyzer.calculate_total_invested_capital()

        # Expected calculation:
        # No P2P Buys
        # Withdrawals: (1.0 * 3000) + (0.5 * 2000) = 3000 + 1000 = 4000
        # Net: 0 - 4000 = -4000
        assert total == -4000.0

    @pytest.mark.asyncio
    async def test_metrics_use_live_quantities_for_cost_basis(self):
        """FIFO holdings-table placeholders must not drive aggregate cost basis."""
        db_manager = Mock()
        db_manager.get_holdings.return_value = pd.DataFrame(
            [
                {
                    "symbol": "BTC",
                    "quantity": 0.2,
                    "average_cost_basis": 20000.0,
                },
                {
                    "symbol": "USDT",
                    "quantity": 999.0,
                    "average_cost_basis": 1.0,
                },
            ]
        )
        db_manager.get_invested_capital_transactions.return_value = pd.DataFrame()

        fetcher = Mock()
        fetcher.fetch_binance_balances.return_value = pd.DataFrame(
            [
                {"symbol": "BTC", "quantity": 0.1},
                {"symbol": "USDT", "quantity": 10.0},
            ]
        )
        enricher = Mock()
        enricher.get_current_prices = AsyncMock(
            return_value={"BTC": 50000.0, "USDT": 1.0}
        )
        config_manager = Mock()
        config_manager.is_testnet_mode = True

        analyzer = PortfolioAnalyzer(
            config={
                "portfolio": {"stablecoin_symbols": ["USDT"]},
                "target_allocation": {"BTC": 1.0},
            },
            db_manager=db_manager,
            fetcher=fetcher,
            enricher=enricher,
            config_manager=config_manager,
        )

        metrics = await analyzer.calculate_portfolio_metrics()

        assert metrics["total_value_usd"] == pytest.approx(5010.0)
        assert metrics["total_cost_basis_usd"] == pytest.approx(2010.0)
        assert metrics["unrealized_pl_usd"] == pytest.approx(3000.0)
        assert metrics["crypto_only_unrealized_pl_usd"] == pytest.approx(3000.0)
