# src/binance_fetcher.py

import datetime
import logging
import time
from typing import Any, Callable, Dict, List, Optional, cast

import pandas as pd
import requests
from binance.client import Client
from binance.exceptions import BinanceAPIException

from .exceptions import NetworkOperationError
from .symbol_mapper import SymbolMapper


class BinanceFetcher:
    """
    A class dedicated to fetching all types of raw data from the Binance API.

    This class handles fetching various types of data from Binance including:
    - Account balances (spot, futures, funding)
    - Transaction history (trades, deposits, withdrawals)
    - Earn product balances and history
    - Dividend history
    - Staking history
    - P2P buy history
    - Spot convert history

    It also provides functionality for transferring funds between wallets.
    """

    def __init__(
        self,
        client: Optional[Client],
        symbol_mapper: SymbolMapper,
        config: Dict[str, Any],
    ):
        """
        Initialize the Binance fetcher.

        Args:
            client: Initialized Binance client
            symbol_mapper: SymbolMapper instance for asset symbol normalization
            config: Configuration dictionary

        Raises:
            ValueError: If client is not provided
        """
        if not client:
            raise ValueError("BinanceFetcher requires an initialized Binance client.")
        self.logger = logging.getLogger(__name__)
        self.binance_client = client
        self.symbol_mappings = symbol_mapper
        self.config = config
        self.target_assets_for_sync = set(
            self.config.get("target_allocation", {}).keys()
        )
        self.target_assets_for_sync.add("USDT")
        self._sync_fetch_failed = False
        self.logger.debug("BinanceFetcher initialized.")

    def reset_sync_fetch_failure(self) -> None:
        self._sync_fetch_failed = False

    def _record_sync_fetch_failure(self) -> None:
        self._sync_fetch_failed = True

    def _handle_binance_api_exception(
        self, e: BinanceAPIException, context: str = ""
    ) -> bool:
        """
        Centralized error handling for Binance API exceptions.

        Args:
            e: The BinanceAPIException that was raised
            context: Additional context about where the error occurred

        Returns:
            bool: True if the error is recoverable and retry might help, False otherwise
        """
        error_code = getattr(e, "code", None)
        error_msg = str(e)

        # Log the error with context
        self.logger.error(
            f"Binance API Error {context}: {error_msg} (Code: {error_code})"
        )

        # Handle specific error codes
        if error_code == -1021:
            # Timestamp out of recvWindow - try to resync time
            self.logger.warning(
                f"Timestamp sync issue {context}. Attempting to resync..."
            )
            self._resync_time()
            return True  # Indicate we can retry

        elif error_code == -2015:
            # Invalid API key/permissions
            self.logger.error(
                f"API key/permission error {context}. Check your API credentials."
            )
            print(
                "❌ Binance API error: Invalid API-key, IP, or permissions for action. Please check your API credentials and permissions."
            )
            return False  # Don't retry

        elif error_code == -1121:
            # Invalid symbol
            self.logger.debug(
                f"Invalid symbol {context}. This might be a temporary issue."
            )
            return False  # Don't retry

        elif error_code in [-6001, -11001]:
            # Invalid asset for Simple Earn
            self.logger.debug(f"Asset not supported for Simple Earn {context}.")
            return False  # Don't retry

        elif (
            "not supported" in error_msg.lower() or "invalid asset" in error_msg.lower()
        ):
            # Handle string-based error messages for unsupported assets
            self.logger.debug(f"Asset not supported {context}: {error_msg}")
            return False  # Don't retry

        else:
            # Unknown error - log and don't retry by default
            self.logger.error(
                f"Unhandled Binance API error {context}: {error_msg} (Code: {error_code})"
            )
            return False  # Don't retry by default

    def _get_start_end_timestamps(
        self,
        source_name: str,
        days_back: int,
        latest_known_ts: Optional[datetime.datetime],
    ) -> Optional[tuple[int, int]]:
        """Helper to calculate the start and end timestamps for an API call."""
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        end_ts = int(now_utc.timestamp() * 1000)

        start_dt: datetime.datetime
        if latest_known_ts:
            effective_start_from_db = latest_known_ts - datetime.timedelta(
                minutes=60
            )  # 1 hour buffer
            fallback_start_from_days = now_utc - datetime.timedelta(days=days_back)
            start_dt = max(effective_start_from_db, fallback_start_from_days)
        else:
            start_dt = now_utc - datetime.timedelta(days=days_back)

        if start_dt >= now_utc:
            self.logger.debug(f"[{source_name}] History is up-to-date. Skipping fetch.")
            return None

        start_ts = int(start_dt.timestamp() * 1000)
        self.logger.debug(
            f"Fetching [{source_name}] data from {start_dt.strftime('%Y-%m-%d %H:%M')} to {now_utc.strftime('%Y-%m-%d %H:%M')}"
        )
        return start_ts, end_ts

    def _get_30day_chunks(
        self,
        start_ts: int,
        end_ts: int,
    ) -> list[tuple[int, int]]:
        """Split a time range into 30-day chunks to stay within Binance API limits.

        Binance Simple Earn endpoints have a 30-day max time range.
        """
        chunks = []
        current_start = start_ts
        while current_start < end_ts:
            chunk_end = min(current_start + 30 * 24 * 60 * 60 * 1000, end_ts)
            chunks.append((current_start, chunk_end))
            current_start = chunk_end
        return chunks

    def _fetch_in_30day_chunks(
        self,
        fetch_func: Callable[[int, int], List[Any]],
        source_name: str,
        start_ts: int,
        end_ts: int,
    ) -> list:
        """Fetch data in 30-day chunks to avoid 'Query time range too large' errors.

        Args:
            fetch_func: Function to call for each chunk. Must accept (start_ms, end_ms) parameters.
            source_name: Name for logging purposes.
            start_ts: Start timestamp in milliseconds.
            end_ts: End timestamp in milliseconds.

        Returns:
            List of all transactions from all chunks.
        """
        chunks = self._get_30day_chunks(start_ts, end_ts)
        all_transactions = []

        for i, (chunk_start, chunk_end) in enumerate(chunks):
            self.logger.debug(
                f"[{source_name}] Fetching chunk {i + 1}/{len(chunks)}: "
                f"{datetime.datetime.fromtimestamp(chunk_start / 1000, tz=datetime.timezone.utc).strftime('%Y-%m-%d')} to "
                f"{datetime.datetime.fromtimestamp(chunk_end / 1000, tz=datetime.timezone.utc).strftime('%Y-%m-%d')}"
            )
            try:
                chunk_transactions = fetch_func(chunk_start, chunk_end)
                if chunk_transactions:
                    all_transactions.extend(chunk_transactions)
            except Exception as e:
                self._record_sync_fetch_failure()
                self.logger.warning(
                    f"[{source_name}] Error fetching chunk {i + 1}/{len(chunks)}: {e}"
                )

        return all_transactions

    def _fetch_paginated_history(
        self, endpoint_path: str, params: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Generic helper to handle paginated endpoints that use 'current' and 'size'."""
        all_rows = []
        params["current"] = 1
        params["size"] = 100  # Max for many of these endpoints

        while True:
            try:
                history = self.binance_client._request_margin_api(
                    "get", endpoint_path, True, data=params
                )
                rows = (
                    history.get("rows", [])
                    if isinstance(history, dict)
                    else history
                    if isinstance(history, list)
                    else []
                )
                if not rows:
                    break
                all_rows.extend(rows)
                if len(rows) < params["size"]:
                    break  # Reached the last page
                params["current"] += 1
            except Exception as e:
                self._record_sync_fetch_failure()
                self.logger.error(
                    f"Error fetching paginated data from {endpoint_path}: {e}"
                )
                break
        return all_rows

    def fetch_binance_balances(self) -> pd.DataFrame:
        """Fetch current balances from Binance Spot wallet."""
        if not self.binance_client:
            self.logger.warning(
                "Binance client not initialized. Cannot fetch Spot balances."
            )
            return pd.DataFrame(columns=pd.Index(["symbol", "quantity"]))

        try:
            self.logger.info(
                "Re-synchronizing time with Binance server for fresh data..."
            )
            server_time = self.binance_client.get_server_time()["serverTime"]
            local_time = int(time.time() * 1000)
            time_offset = server_time - local_time
            self.binance_client.timestamp_offset = time_offset
            self.logger.info(
                f"Time re-synchronized for balance fetch. Offset: {time_offset}ms."
            )
        except Exception as e:
            self.logger.error(
                f"Could not re-sync time for balance fetch: {e}. Proceeding with old offset."
            )

        self.logger.info("Fetching current spot wallet balances...")

        # Add retry logic for balance fetching
        retries = 3
        wait_time_seconds = 15
        api_timeout = self.config.get("apis", {}).get("binance", {}).get("timeout", 180)

        while retries > 0:
            try:
                account_info = self.binance_client.get_account()

                balances_raw = account_info.get("balances", [])
                if not balances_raw:
                    self.logger.info("Fetched 0 balances from Binance Spot wallet.")
                    return pd.DataFrame(columns=pd.Index(["symbol", "quantity"]))

                processed_balances = []
                for b in balances_raw:
                    quantity = float(b.get("free", 0.0)) + float(b.get("locked", 0.0))
                    if quantity > 1e-8:
                        final_symbol = self.symbol_mappings.normalize_symbol(
                            b.get("asset", "")
                        )

                        # Skip known fiat currencies to prevent unnecessary discovery attempts
                        if final_symbol in [
                            "EUR",
                            "JPY",
                            "BRL",
                            "ARS",
                            "CZK",
                            "MXN",
                            "UAH",
                            "ZAR",
                            "TRY",
                        ]:
                            self.logger.debug(
                                f"Skipping known fiat currency: {final_symbol}"
                            )
                            continue

                        if final_symbol:
                            processed_balances.append(
                                {"symbol": final_symbol, "quantity": quantity}
                            )

                if not processed_balances:
                    return pd.DataFrame(columns=pd.Index(["symbol", "quantity"]))

                df = pd.DataFrame(processed_balances)
                # Consolidate any duplicate symbols (e.g. from LD-prefixed assets)
                df = df.groupby("symbol", as_index=False)["quantity"].sum()

                self.logger.debug(
                    f"Fetched and consolidated {len(df)} non-zero balances."
                )
                return cast(pd.DataFrame, df)

            except BinanceAPIException as e:
                # Use our centralized error handling
                if self._handle_binance_api_exception(e, "fetching spot balances"):
                    # For recoverable errors, retry
                    retries -= 1
                    if retries > 0:
                        self.logger.info(
                            f"Retrying balance fetch in {wait_time_seconds}s... ({retries} retries left)"
                        )
                        time.sleep(wait_time_seconds)
                    else:
                        self.logger.error(
                            "Failed to fetch Spot balances after multiple retries."
                        )
                        break
                else:
                    # For non-recoverable errors, don't retry
                    self.logger.error(
                        f"Non-recoverable Binance API Error fetching Spot balances: {e}"
                    )
                    break
            except (
                requests.exceptions.ReadTimeout,
                requests.exceptions.ConnectionError,
            ) as e:
                retries -= 1
                self.logger.error(
                    f"Network error fetching Binance Spot balances: {e}. Retries left: {retries}."
                )
                if retries > 0:
                    self.logger.info(f"Waiting {wait_time_seconds}s before retrying...")
                    time.sleep(wait_time_seconds)
                else:
                    self.logger.error(
                        "Failed to fetch Spot balances after multiple retries due to network errors."
                    )
            except Exception as e:
                self.logger.error(
                    f"Unexpected error fetching Spot balances: {e}", exc_info=True
                )
                break

        return pd.DataFrame(columns=pd.Index(["symbol", "quantity"]))

    def fetch_binance_transactions(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts: Optional[datetime.datetime] = None,
    ) -> List[Dict[str, Any]]:
        time_window = self._get_start_end_timestamps(
            source_name, days_back, latest_known_ts
        )
        if not time_window:
            return []
        start_ts, _ = time_window
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        current_chunk_start_dt = pd.to_datetime(
            start_ts, unit="ms", utc=True
        ).to_pydatetime()
        raw_transactions = []
        stablecoin_quotes = self.config.get("portfolio", {}).get(
            "stablecoin_symbols", ["USDT"]
        )
        crypto_quotes = [
            s
            for s in self.config.get("portfolio", {}).get("crypto_quotes", ["BTC"])
            if s in self.target_assets_for_sync
        ]
        all_quotes_to_check = sorted(list(set(stablecoin_quotes + crypto_quotes)))
        potential_base_assets = [
            s for s in self.target_assets_for_sync if s not in stablecoin_quotes
        ]
        processed_pairs = set()

        try:
            for base_asset in potential_base_assets:
                for quote_asset in all_quotes_to_check:
                    if base_asset == quote_asset:
                        continue
                    pair = f"{base_asset}{quote_asset}"
                    if pair in processed_pairs:
                        continue
                    processed_pairs.add(pair)

                    chunk_start = current_chunk_start_dt
                    while chunk_start < now_utc:
                        chunk_end = min(
                            chunk_start + datetime.timedelta(hours=23), now_utc
                        )
                        try:
                            trades = self.binance_client.get_my_trades(
                                symbol=pair,
                                startTime=int(chunk_start.timestamp() * 1000),
                                endTime=int(chunk_end.timestamp() * 1000),
                                limit=1000,
                            )
                            for trade in trades:
                                timestamp = pd.to_datetime(
                                    trade.get("time"), unit="ms", utc=True
                                )
                                if pd.isna(timestamp):
                                    self.logger.warning(
                                        f"Skipping trade with invalid timestamp: {trade}"
                                    )
                                    continue
                                raw_transactions.append(
                                    {
                                        "tx_type": "TRADE",
                                        "timestamp": timestamp,
                                        "source": "Binance Trade",
                                        "transaction_hash": f"binance_trade_{trade['id']}",
                                        "raw_data": {
                                            "base_asset": self.symbol_mappings.normalize_symbol(
                                                base_asset
                                            ),
                                            "quote_asset": self.symbol_mappings.normalize_symbol(
                                                quote_asset
                                            ),
                                            "is_buyer": trade["isBuyer"],
                                            "quantity": float(trade["qty"]),
                                            "price": float(trade["price"]),
                                            "fee_quantity": float(trade["commission"]),
                                            "fee_currency": self.symbol_mappings.normalize_symbol(
                                                trade["commissionAsset"]
                                            ),
                                        },
                                    }
                                )
                        except BinanceAPIException as e:
                            # Use our centralized error handling for trade fetching
                            if e.code == -1121:
                                self.logger.debug(f"Invalid pair: {pair}. Skipping.")
                                break  # Invalid pair, no point retrying
                            else:
                                self._record_sync_fetch_failure()
                                # For other API errors, use our centralized handling
                                if self._handle_binance_api_exception(
                                    e, f"fetching trades for {pair} in {source_name}"
                                ):
                                    # If recoverable, we could retry, but for now just log and continue
                                    self.logger.warning(
                                        f"[{source_name}] Recoverable API Error for {pair}, continuing with other pairs: {e}"
                                    )
                                else:
                                    # Non-recoverable error, log and break this pair
                                    self.logger.error(
                                        f"[{source_name}] Non-recoverable API Error fetching trades for {pair}: {e}"
                                    )
                                    break
                        except Exception as e:
                            self._record_sync_fetch_failure()
                            self.logger.error(
                                f"[{source_name}] Unexpected error fetching trades for {pair}: {e}"
                            )
                        chunk_start = chunk_end
            return raw_transactions
        except Exception as e:
            self.logger.error(
                f"Unexpected error fetching Binance transactions: {e}", exc_info=True
            )
            raise NetworkOperationError(f"Failed to fetch Binance transactions: {e}")

    def fetch_deposit_history(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts: Optional[datetime.datetime] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        time_window = self._get_start_end_timestamps(
            source_name, days_back, latest_known_ts
        )
        if not time_window:
            return []
        start_ms, end_ms = time_window
        raw_transactions = []
        try:
            for deposit in self.binance_client.get_deposit_history(
                startTime=start_ms, endTime=end_ms, status=1
            ):
                timestamp = pd.to_datetime(
                    deposit.get("insertTime"), unit="ms", utc=True
                )
                if pd.isna(timestamp):
                    continue
                normalized_symbol = self.symbol_mappings.normalize_symbol(
                    deposit.get("coin").upper()
                )
                if normalized_symbol not in self.target_assets_for_sync:
                    continue
                raw_transactions.append(
                    {
                        "tx_type": "DEPOSIT",
                        "timestamp": timestamp,
                        "source": "Binance Deposit",
                        "transaction_hash": deposit.get("txId"),
                        "raw_data": {
                            "symbol": normalized_symbol,
                            "quantity": float(deposit.get("amount", 0)),
                            "notes": f"Network: {deposit.get('network')}",
                        },
                    }
                )
            return raw_transactions
        except BinanceAPIException as e:
            # Use our centralized error handling
            if self._handle_binance_api_exception(
                e, f"fetching deposit history for {source_name}"
            ):
                # If error is recoverable, try once more
                try:
                    for deposit in self.binance_client.get_deposit_history(
                        startTime=start_ms, endTime=end_ms, status=1
                    ):
                        timestamp = pd.to_datetime(
                            deposit.get("insertTime"), unit="ms", utc=True
                        )
                        if pd.isna(timestamp):
                            continue
                        normalized_symbol = self.symbol_mappings.normalize_symbol(
                            deposit.get("coin").upper()
                        )
                        if normalized_symbol not in self.target_assets_for_sync:
                            continue
                        raw_transactions.append(
                            {
                                "tx_type": "DEPOSIT",
                                "timestamp": timestamp,
                                "source": "Binance Deposit",
                                "transaction_hash": deposit.get("txId"),
                                "raw_data": {
                                    "symbol": normalized_symbol,
                                    "quantity": float(deposit.get("amount", 0)),
                                    "notes": f"Network: {deposit.get('network')}",
                                },
                            }
                        )
                    return raw_transactions
                except BinanceAPIException as e2:
                    self.logger.error(
                        f"Error fetching deposit history after retry: {e2}",
                        exc_info=True,
                    )
                    print(f"❌ Binance API error: {e2}")
            # Non-recoverable error or retry failed
            return None
        except Exception as e:
            self.logger.error(
                f"Unexpected error fetching deposit history: {e}", exc_info=True
            )
            print(f"❌ Unexpected error: {e}")

    def fetch_withdrawal_history(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts: Optional[datetime.datetime] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        time_window = self._get_start_end_timestamps(
            source_name, days_back, latest_known_ts
        )
        if not time_window:
            return []
        start_ms, end_ms = time_window
        raw_transactions = []
        try:
            for withdrawal in self.binance_client.get_withdraw_history(
                startTime=start_ms, endTime=end_ms, status=6
            ):
                timestamp = pd.to_datetime(withdrawal.get("applyTime"), utc=True)
                if pd.isna(timestamp):
                    continue
                normalized_symbol = self.symbol_mappings.normalize_symbol(
                    withdrawal.get("coin").upper()
                )
                if normalized_symbol not in self.target_assets_for_sync:
                    continue
                raw_transactions.append(
                    {
                        "tx_type": "WITHDRAWAL",
                        "timestamp": timestamp,
                        "source": "Binance Withdrawal",
                        "transaction_hash": withdrawal.get("txId")
                        or f"binance_withdraw_{withdrawal.get('id')}",
                        "raw_data": {
                            "symbol": normalized_symbol,
                            "quantity": float(withdrawal.get("amount", 0)),
                            "fee_quantity": float(
                                withdrawal.get("transactionFee", 0.0)
                            ),
                            "fee_currency": normalized_symbol,
                        },
                    }
                )
            return raw_transactions
        except BinanceAPIException as e:
            # Use our centralized error handling
            if self._handle_binance_api_exception(
                e, f"fetching withdrawal history for {source_name}"
            ):
                # If error is recoverable, try once more
                try:
                    for withdrawal in self.binance_client.get_withdraw_history(
                        startTime=start_ms, endTime=end_ms, status=6
                    ):
                        timestamp = pd.to_datetime(
                            withdrawal.get("applyTime"), utc=True
                        )
                        if pd.isna(timestamp):
                            continue
                        normalized_symbol = self.symbol_mappings.normalize_symbol(
                            withdrawal.get("coin").upper()
                        )
                        if normalized_symbol not in self.target_assets_for_sync:
                            continue
                        raw_transactions.append(
                            {
                                "tx_type": "WITHDRAWAL",
                                "timestamp": timestamp,
                                "source": "Binance Withdrawal",
                                "transaction_hash": withdrawal.get("txId")
                                or f"binance_withdraw_{withdrawal.get('id')}",
                                "raw_data": {
                                    "symbol": normalized_symbol,
                                    "quantity": float(withdrawal.get("amount", 0)),
                                    "fee_quantity": float(
                                        withdrawal.get("transactionFee", 0.0)
                                    ),
                                    "fee_currency": normalized_symbol,
                                },
                            }
                        )
                    return raw_transactions
                except BinanceAPIException as e2:
                    self.logger.error(
                        f"Error fetching withdrawal history after retry: {e2}",
                        exc_info=True,
                    )
                    print(f"❌ Binance API error: {e2}")
            # Non-recoverable error or retry failed
            return None
        except Exception as e:
            self.logger.error(
                f"Unexpected error fetching withdrawal history: {e}", exc_info=True
            )
            print(f"❌ Unexpected error: {e}")

    def fetch_p2p_usdt_buys(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts: Optional[datetime.datetime] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Fetches P2P buy history, filtering for COMPLETED trades first and then
        de-duplicating by orderNumber to ensure absolute accuracy.
        """
        time_window = self._get_start_end_timestamps(
            source_name, days_back, latest_known_ts
        )
        if not time_window:
            return []
        start_ms, end_ms = time_window

        p2p_fiat_currency = (
            self.config.get("portfolio", {}).get("p2p_fiat_currency", "PHP").upper()
        )

        all_completed_trades = []
        current_page = 1
        PAGE_SIZE = 100

        try:
            while True:
                history = self.binance_client.get_c2c_trade_history(
                    tradeType="BUY",
                    page=current_page,
                    rows=PAGE_SIZE,
                    startTimestamp=start_ms,
                    endTimestamp=end_ms,
                )
                trades_in_page = history.get("data", [])
                if not trades_in_page:
                    break

                for trade in trades_in_page:
                    # Step 1: Filter for only completed trades. The status is 'COMPLETED'.
                    if trade.get("orderStatus") == "COMPLETED":
                        all_completed_trades.append(trade)

                if len(trades_in_page) < PAGE_SIZE:
                    break
                current_page += 1
                time.sleep(0.5)
            # Step 2: De-duplicate the COMPLETED trades by orderNumber to be 100% safe.
            # This handles the case where the API might send the same completed order twice.
            unique_trades = {
                trade["orderNumber"]: trade for trade in all_completed_trades
            }
            final_trades = list(unique_trades.values())

            raw_transactions = []
            for trade in final_trades:
                raw_transactions.append(
                    {
                        "tx_type": "P2P_BUY",
                        "timestamp": pd.to_datetime(
                            trade.get("createTime"), unit="ms", utc=True
                        ),
                        "source": "Binance P2P Buy",
                        "transaction_hash": trade.get("orderNumber"),
                        "raw_data": {
                            "asset": "USDT",
                            "quantity": float(trade.get("amount", 0)),
                            "fiat_currency": p2p_fiat_currency,
                            "fiat_amount": float(trade.get("totalPrice", 0)),
                        },
                    }
                )

            self.logger.debug(
                f"Found {len(raw_transactions)} COMPLETED and de-duplicated P2P buy transactions."
            )
            return raw_transactions
        except BinanceAPIException as e:
            # Use our centralized error handling
            if self._handle_binance_api_exception(
                e, f"fetching P2P USDT buys for {source_name}"
            ):
                # If error is recoverable, try once more
                try:
                    current_page = 1
                    all_completed_trades = []
                    while True:
                        history = self.binance_client.get_c2c_trade_history(
                            tradeType="BUY",
                            page=current_page,
                            rows=PAGE_SIZE,
                            startTimestamp=start_ms,
                            endTimestamp=end_ms,
                        )
                        trades_in_page = history.get("data", [])
                        if not trades_in_page:
                            break
                        for trade in trades_in_page:
                            if trade.get("orderStatus") == "COMPLETED":
                                all_completed_trades.append(trade)
                        if len(trades_in_page) < PAGE_SIZE:
                            break
                        current_page += 1
                    # Step 2: De-duplicate the COMPLETED trades by orderNumber to be 100% safe.
                    # This handles the case where the API might send the same completed order twice.
                    unique_trades = {
                        trade["orderNumber"]: trade for trade in all_completed_trades
                    }
                    final_trades = list(unique_trades.values())

                    raw_transactions = []
                    for trade in final_trades:
                        raw_transactions.append(
                            {
                                "tx_type": "P2P_BUY",
                                "timestamp": pd.to_datetime(
                                    trade.get("createTime"), unit="ms", utc=True
                                ),
                                "source": "Binance P2P Buy",
                                "transaction_hash": trade.get("orderNumber"),
                                "raw_data": {
                                    "asset": "USDT",
                                    "quantity": float(trade.get("amount", 0)),
                                    "fiat_currency": p2p_fiat_currency,
                                    "fiat_amount": float(trade.get("totalPrice", 0)),
                                },
                            }
                        )

                    self.logger.debug(
                        f"Found {len(raw_transactions)} COMPLETED and de-duplicated P2P buy transactions."
                    )
                    return raw_transactions
                except BinanceAPIException as e2:
                    self.logger.error(
                        f"Error fetching P2P USDT buys after retry: {e2}",
                        exc_info=True,
                    )
                    print(f"❌ Binance API error: {e2}")
            # Non-recoverable error or retry failed
            return None
        except Exception as e:
            self.logger.error(
                f"Unexpected error fetching P2P USDT buys: {e}", exc_info=True
            )
            print(f"❌ Unexpected error: {e}")

    def fetch_p2p_usdt_sells(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts: Optional[datetime.datetime] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Fetches P2P sell history (when user cashes out to fiat), filtering for COMPLETED trades
        and de-duplicating by orderNumber to ensure absolute accuracy.
        """
        time_window = self._get_start_end_timestamps(
            source_name, days_back, latest_known_ts
        )
        if not time_window:
            return []
        start_ms, end_ms = time_window

        p2p_fiat_currency = (
            self.config.get("portfolio", {}).get("p2p_fiat_currency", "PHP").upper()
        )

        all_completed_trades = []
        current_page = 1
        PAGE_SIZE = 100

        try:
            while True:
                history = self.binance_client.get_c2c_trade_history(
                    tradeType="SELL",
                    page=current_page,
                    rows=PAGE_SIZE,
                    startTimestamp=start_ms,
                    endTimestamp=end_ms,
                )
                trades_in_page = history.get("data", [])
                if not trades_in_page:
                    break

                for trade in trades_in_page:
                    # Step 1: Filter for only completed trades. The status is 'COMPLETED'.
                    if trade.get("orderStatus") == "COMPLETED":
                        all_completed_trades.append(trade)

                if len(trades_in_page) < PAGE_SIZE:
                    break
                current_page += 1
                time.sleep(0.5)
            # Step 2: De-duplicate the COMPLETED trades by orderNumber to be 100% safe.
            # This handles the case where the API might send the same completed order twice.
            unique_trades = {
                trade["orderNumber"]: trade for trade in all_completed_trades
            }
            final_trades = list(unique_trades.values())

            raw_transactions = []
            for trade in final_trades:
                raw_transactions.append(
                    {
                        "tx_type": "P2P_SELL",
                        "timestamp": pd.to_datetime(
                            trade.get("createTime"), unit="ms", utc=True
                        ),
                        "source": "Binance P2P Sell",
                        "transaction_hash": trade.get("orderNumber"),
                        "raw_data": {
                            "asset": "USDT",
                            "quantity": float(trade.get("amount", 0)),
                            "fiat_currency": p2p_fiat_currency,
                            "fiat_amount": float(trade.get("totalPrice", 0)),
                        },
                    }
                )

            self.logger.debug(
                f"Found {len(raw_transactions)} COMPLETED and de-duplicated P2P sell transactions."
            )
            return raw_transactions
        except BinanceAPIException as e:
            # Use our centralized error handling
            if self._handle_binance_api_exception(
                e, f"fetching P2P USDT sells for {source_name}"
            ):
                # If error is recoverable, try once more
                try:
                    current_page = 1
                    all_completed_trades = []
                    while True:
                        history = self.binance_client.get_c2c_trade_history(
                            tradeType="SELL",
                            page=current_page,
                            rows=PAGE_SIZE,
                            startTimestamp=start_ms,
                            endTimestamp=end_ms,
                        )
                        trades_in_page = history.get("data", [])
                        if not trades_in_page:
                            break
                        for trade in trades_in_page:
                            if trade.get("orderStatus") == "COMPLETED":
                                all_completed_trades.append(trade)
                        if len(trades_in_page) < PAGE_SIZE:
                            break
                        current_page += 1
                    # Step 2: De-duplicate the COMPLETED trades by orderNumber to be 100% safe.
                    # This handles the case where the API might send the same completed order twice.
                    unique_trades = {
                        trade["orderNumber"]: trade for trade in all_completed_trades
                    }
                    final_trades = list(unique_trades.values())

                    raw_transactions = []
                    for trade in final_trades:
                        raw_transactions.append(
                            {
                                "tx_type": "P2P_SELL",
                                "timestamp": pd.to_datetime(
                                    trade.get("createTime"), unit="ms", utc=True
                                ),
                                "source": "Binance P2P Sell",
                                "transaction_hash": trade.get("orderNumber"),
                                "raw_data": {
                                    "asset": "USDT",
                                    "quantity": float(trade.get("amount", 0)),
                                    "fiat_currency": p2p_fiat_currency,
                                    "fiat_amount": float(trade.get("totalPrice", 0)),
                                },
                            }
                        )

                    self.logger.debug(
                        f"Found {len(raw_transactions)} COMPLETED and de-duplicated P2P sell transactions."
                    )
                    return raw_transactions
                except BinanceAPIException as e2:
                    self.logger.error(
                        f"Error fetching P2P USDT sells after retry: {e2}",
                        exc_info=True,
                    )
                    print(f"❌ Binance API error: {e2}")
            # Non-recoverable error or retry failed
            return None
        except Exception as e:
            self.logger.error(
                f"Unexpected error fetching P2P USDT sells: {e}", exc_info=True
            )
            print(f"❌ Unexpected error: {e}")

    def fetch_spot_convert_history(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts: Optional[datetime.datetime] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        time_window = self._get_start_end_timestamps(
            source_name, days_back, latest_known_ts
        )
        if not time_window:
            return []
        start_ms, end_ms = time_window
        raw_transactions = []
        try:
            history = self.binance_client.get_convert_trade_history(
                startTime=start_ms, endTime=end_ms, limit=1000
            )
            for trade in history.get("list", []):
                if trade.get("orderStatus") == "SUCCESS":
                    timestamp = pd.to_datetime(
                        trade.get("createTime"), unit="ms", utc=True
                    )
                    if pd.isna(timestamp):
                        continue
                    from_asset = self.symbol_mappings.normalize_symbol(
                        trade["fromAsset"].upper()
                    )
                    to_asset = self.symbol_mappings.normalize_symbol(
                        trade["toAsset"].upper()
                    )
                    if not (
                        from_asset in self.target_assets_for_sync
                        or to_asset in self.target_assets_for_sync
                    ):
                        continue
                    raw_transactions.append(
                        {
                            "tx_type": "CONVERT",
                            "timestamp": timestamp,
                            "source": "Binance Convert",
                            "transaction_hash": f"convert_{trade.get('quoteId')}",
                            "raw_data": {
                                "from_asset": from_asset,
                                "from_quantity": float(trade["fromAmount"]),
                                "to_asset": to_asset,
                                "to_quantity": float(trade["toAmount"]),
                            },
                        }
                    )
            return raw_transactions
        except BinanceAPIException as e:
            # Use our centralized error handling
            if self._handle_binance_api_exception(
                e, f"fetching spot convert history for {source_name}"
            ):
                # If error is recoverable, try once more
                try:
                    history = self.binance_client.get_convert_trade_history(
                        startTime=start_ms, endTime=end_ms, limit=1000
                    )
                    for trade in history.get("list", []):
                        if trade.get("orderStatus") == "SUCCESS":
                            timestamp = pd.to_datetime(
                                trade.get("createTime"), unit="ms", utc=True
                            )
                            if pd.isna(timestamp):
                                continue
                            from_asset = self.symbol_mappings.normalize_symbol(
                                trade["fromAsset"].upper()
                            )
                            to_asset = self.symbol_mappings.normalize_symbol(
                                trade["toAsset"].upper()
                            )
                            if not (
                                from_asset in self.target_assets_for_sync
                                or to_asset in self.target_assets_for_sync
                            ):
                                continue
                            raw_transactions.append(
                                {
                                    "tx_type": "CONVERT",
                                    "timestamp": timestamp,
                                    "source": "Binance Convert",
                                    "transaction_hash": f"convert_{trade.get('quoteId')}",
                                    "raw_data": {
                                        "from_asset": from_asset,
                                        "from_quantity": float(trade["fromAmount"]),
                                        "to_asset": to_asset,
                                        "to_quantity": float(trade["toAmount"]),
                                    },
                                }
                            )
                    return raw_transactions
                except BinanceAPIException as e2:
                    self.logger.error(
                        f"Error fetching spot convert history after retry: {e2}",
                        exc_info=True,
                    )
                    print(f"❌ Binance API error: {e2}")
            # Non-recoverable error or retry failed
            return None
        except Exception as e:
            self.logger.error(
                f"Unexpected error fetching spot convert history: {e}", exc_info=True
            )
            print(f"❌ Unexpected error: {e}")

    def fetch_simple_earn_balances(
        self, spot_balances_df: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Efficiently fetch balances from Binance Simple Earn Flexible products
        by only checking for assets that exist in the provided spot balances dataframe.
        """
        if not self.binance_client or spot_balances_df.empty:
            self.logger.info(
                "Binance client not available or no spot balances to check for Earn positions."
            )
            return {}

        earn_balances_aggregated: Dict[str, float] = {}
        assets_to_check_api = spot_balances_df["symbol"].unique().tolist()
        self.logger.info(
            f"Fetching Simple Earn Flexible balances for the {len(assets_to_check_api)} assets found in your spot wallet..."
        )

        for asset_api_name in assets_to_check_api:
            try:
                if not asset_api_name:
                    continue
                positions = (
                    self.binance_client.get_simple_earn_flexible_product_position(
                        asset=asset_api_name
                    )
                )
                if (
                    positions
                    and isinstance(positions.get("rows"), list)
                    and positions["rows"]
                ):
                    total_amount_for_asset = sum(
                        float(pos.get("totalAmount", 0.0)) for pos in positions["rows"]
                    )
                    if total_amount_for_asset > 0:
                        earn_balances_aggregated[asset_api_name] = (
                            total_amount_for_asset
                        )

                # A small delay to be polite to the API
                time.sleep(0.2)
            except BinanceAPIException as e:
                # Use our centralized error handling
                if not self._handle_binance_api_exception(
                    e, f"checking Simple Earn for {asset_api_name}"
                ):
                    # For non-recoverable errors, just log and continue with other assets
                    self.logger.error(
                        f"Non-recoverable API Error checking Simple Earn for {asset_api_name}: {e}"
                    )
                # Continue with other assets regardless of error type
            except Exception as e:
                self.logger.error(
                    f"Unexpected error checking Simple Earn for {asset_api_name}: {e}"
                )

        self.logger.info(
            f"Finished checking Earn balances. Found holdings for {len(earn_balances_aggregated)} asset(s)."
        )
        return earn_balances_aggregated

    def fetch_simple_earn_rewards(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts: Optional[datetime.datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Fetches raw Simple Earn flexible reward data with robust pagination.

        NOTE: Binance has deprecated the Simple Earn rewards endpoint.
        With auto-earn enabled, rewards are typically compounded automatically
        into your balance rather than paid as separate transactions.

        If you need reward tracking, check your Simple Earn balance increases
        or export from Binance web interface.
        """
        time_window = self._get_start_end_timestamps(
            source_name, days_back, latest_known_ts
        )
        if not time_window:
            return []
        start_ms, end_ms = time_window

        raw_transactions = []
        current_page = 1
        endpoint_path = "simple-earn/flexible/history/rewardRecord"

        while True:
            try:
                params = {
                    "type": "FLEXIBLE",
                    "startTime": start_ms,
                    "endTime": end_ms,
                    "current": current_page,
                    "size": 100,
                }
                response = self.binance_client._request_margin_api(
                    "get", endpoint_path, True, data=params
                )
                rows = response.get("rows", [])
                if not rows:
                    break

                for item in rows:
                    timestamp = pd.to_datetime(item.get("time"), unit="ms", utc=True)
                    if pd.isna(timestamp):
                        continue

                    normalized_symbol = self.symbol_mappings.normalize_symbol(
                        item.get("asset", "").upper()
                    )
                    if normalized_symbol not in self.target_assets_for_sync:
                        continue

                    raw_transactions.append(
                        {
                            "tx_type": "EARN_REWARD",
                            "timestamp": timestamp,
                            "source": f"Binance Simple Earn Reward ({item.get('type')})",
                            "transaction_hash": str(item.get("tranId")),
                            "raw_data": {
                                "symbol": normalized_symbol,
                                "quantity": float(item.get("rewards", 0.0)),
                            },
                        }
                    )

                if len(rows) < 100:
                    break
                current_page += 1
            except Exception as e:
                # Log as warning - endpoint is deprecated
                # Auto-earn rewards are compounded, not paid separately
                self.logger.warning(
                    f"Simple Earn rewards endpoint unavailable (Page {current_page}): {e}. "
                    "Binance has deprecated this endpoint. With auto-earn enabled, "
                    "rewards are compounded into your balance automatically."
                )
                break
        return raw_transactions

    def fetch_simple_earn_subscriptions(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts: Optional[datetime.datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Fetches raw Simple Earn flexible subscription data with robust pagination.

        Uses 30-day chunks to avoid Binance API 'Query time range too large' errors.
        """
        time_window = self._get_start_end_timestamps(
            source_name, days_back, latest_known_ts
        )
        if not time_window:
            return []
        start_ms, end_ms = time_window

        def fetch_chunk(chunk_start: int, chunk_end: int) -> List[Dict[str, Any]]:
            """Fetch subscriptions for a single 30-day chunk."""
            raw_transactions = []
            current_page = 1
            endpoint_path = "simple-earn/flexible/history/subscriptionRecord"

            while True:
                try:
                    params = {
                        "startTime": chunk_start,
                        "endTime": chunk_end,
                        "current": current_page,
                        "size": 100,
                    }
                    response = self.binance_client._request_margin_api(
                        "get", endpoint_path, True, data=params
                    )
                    rows = response.get("rows", [])
                    if not rows:
                        break

                    for item in rows:
                        timestamp = pd.to_datetime(
                            item.get("time"), unit="ms", utc=True
                        )
                        if pd.isna(timestamp):
                            continue
                        normalized_symbol = self.symbol_mappings.normalize_symbol(
                            item.get("asset", "").upper()
                        )
                        if normalized_symbol not in self.target_assets_for_sync:
                            continue
                        raw_transactions.append(
                            {
                                "tx_type": "EARN_SUBSCRIPTION",
                                "timestamp": timestamp,
                                "source": "Binance Simple Earn Subscription",
                                "transaction_hash": str(item.get("purchaseId")),
                                "raw_data": {
                                    "symbol": normalized_symbol,
                                    "quantity": float(item.get("amount", 0.0)),
                                },
                            }
                        )

                    if len(rows) < 100:
                        break
                    current_page += 1
                except Exception as e:
                    self._record_sync_fetch_failure()
                    self.logger.warning(
                        f"Error fetching Simple Earn subscriptions (Page {current_page}): {e}"
                    )
                    break
            return raw_transactions

        return self._fetch_in_30day_chunks(fetch_chunk, source_name, start_ms, end_ms)

    def fetch_simple_earn_redemptions(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts: Optional[datetime.datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Fetches raw Simple Earn flexible redemption data with robust pagination.

        Uses 30-day chunks to avoid Binance API 'Query time range too large' errors.
        """
        time_window = self._get_start_end_timestamps(
            source_name, days_back, latest_known_ts
        )
        if not time_window:
            return []
        start_ms, end_ms = time_window

        def fetch_chunk(chunk_start: int, chunk_end: int) -> List[Dict[str, Any]]:
            """Fetch redemptions for a single 30-day chunk."""
            raw_transactions = []
            current_page = 1
            endpoint_path = "simple-earn/flexible/history/redemptionRecord"

            while True:
                try:
                    params = {
                        "startTime": chunk_start,
                        "endTime": chunk_end,
                        "current": current_page,
                        "size": 100,
                    }
                    response = self.binance_client._request_margin_api(
                        "get", endpoint_path, True, data=params
                    )
                    rows = response.get("rows", [])
                    if not rows:
                        break

                    for item in rows:
                        timestamp = pd.to_datetime(
                            item.get("time"), unit="ms", utc=True
                        )
                        if pd.isna(timestamp):
                            continue
                        normalized_symbol = self.symbol_mappings.normalize_symbol(
                            item.get("asset", "").upper()
                        )
                        if normalized_symbol not in self.target_assets_for_sync:
                            continue
                        raw_transactions.append(
                            {
                                "tx_type": "EARN_REDEMPTION",
                                "timestamp": timestamp,
                                "source": "Binance Simple Earn Redemption",
                                "transaction_hash": str(item.get("redeemId")),
                                "raw_data": {
                                    "symbol": normalized_symbol,
                                    "quantity": float(item.get("amount", 0.0)),
                                },
                            }
                        )

                    if len(rows) < 100:
                        break
                    current_page += 1
                except Exception as e:
                    self._record_sync_fetch_failure()
                    self.logger.warning(
                        f"Error fetching Simple Earn redemptions (Page {current_page}): {e}"
                    )
                    break
            return raw_transactions

        return self._fetch_in_30day_chunks(fetch_chunk, source_name, start_ms, end_ms)

    def fetch_dividend_history(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts: Optional[datetime.datetime] = None,
    ) -> List[Dict[str, Any]]:
        time_window = self._get_start_end_timestamps(
            source_name, days_back, latest_known_ts
        )
        if not time_window:
            return []
        start_ms, end_ms = time_window
        raw_transactions = []
        try:
            for item in self.binance_client.get_asset_dividend_history(
                startTime=start_ms, endTime=end_ms, limit=500
            ).get("rows", []):
                timestamp = pd.to_datetime(item.get("divTime"), unit="ms", utc=True)
                if pd.isna(timestamp):
                    continue
                normalized_symbol = self.symbol_mappings.normalize_symbol(
                    item.get("asset", "").upper()
                )
                if normalized_symbol not in self.target_assets_for_sync:
                    continue
                raw_transactions.append(
                    {
                        "tx_type": "DIVIDEND",
                        "timestamp": timestamp,
                        "source": "Binance Dividend",
                        "transaction_hash": str(item.get("tranId")),
                        "raw_data": {
                            "symbol": normalized_symbol,
                            "quantity": float(item.get("amount", 0.0)),
                            "notes": item.get("enInfo", ""),
                        },
                    }
                )
        except BinanceAPIException as e:
            # Use our centralized error handling
            if self._handle_binance_api_exception(
                e, f"fetching dividend history for {source_name}"
            ):
                # Log that we're skipping due to recoverable error and continue
                self.logger.warning(
                    f"Skipping dividend history for {source_name} due to recoverable API error"
                )
            # For both recoverable and non-recoverable errors, return what we have
        except Exception as e:
            self.logger.error(f"Error fetching dividend history: {e}")
        return raw_transactions

    @staticmethod
    def _response_rows(response: Any) -> List[Any]:
        """Return rows from a Binance response that wraps lists in {'rows': [...]}."""
        if isinstance(response, dict):
            rows = response.get("rows", [])
            return rows if isinstance(rows, list) else []
        return response or []

    def fetch_staking_history(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts_map: Optional[Dict[str, datetime.datetime]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetch staking history for subscriptions, redemptions, and interest.

        Uses new Binance staking endpoints (2026+):
        - ETH staking: get_staking_history_us(), margin_v1_get_eth_staking_eth_history_*()
        - SOL staking: margin_v1_get_sol_staking_sol_history_*()

        Uses 30-day chunks to avoid Binance API 'Query time range too large' errors.

        NOTE: Old endpoint /sapi/v1/staking/history is deprecated.
        """
        if latest_known_ts_map is None:
            latest_known_ts_map = {}

        # Calculate time window
        time_window = self._get_start_end_timestamps("Binance Staking", days_back, None)
        if not time_window:
            return []
        start_ms, end_ms = time_window

        def fetch_all_for_chunk(
            chunk_start: int, chunk_end: int
        ) -> List[Dict[str, Any]]:
            """Fetch all staking data for a single 30-day chunk."""
            chunk_txs = []

            # Fetch ETH staking history
            try:
                eth_txs = self._fetch_eth_staking_history(chunk_start, chunk_end)
                chunk_txs.extend(eth_txs)
            except Exception as e:
                self._record_sync_fetch_failure()
                self.logger.warning(
                    f"ETH staking history fetch skipped: {e}. "
                    "ETH staking may not be available or enabled."
                )

            # Fetch SOL staking history
            try:
                sol_txs = self._fetch_sol_staking_history(chunk_start, chunk_end)
                chunk_txs.extend(sol_txs)
            except Exception as e:
                self._record_sync_fetch_failure()
                self.logger.warning(
                    f"SOL staking history fetch skipped: {e}. "
                    "SOL staking may not be available or enabled."
                )

            # Fetch general staking rewards (if any)
            try:
                rewards_txs = self._fetch_general_staking_rewards(
                    chunk_start, chunk_end
                )
                chunk_txs.extend(rewards_txs)
            except Exception as e:
                self._record_sync_fetch_failure()
                self.logger.warning(
                    f"General staking rewards fetch skipped: {e}. "
                    "This endpoint may be deprecated by Binance."
                )

            return chunk_txs

        return self._fetch_in_30day_chunks(
            fetch_all_for_chunk, "Binance Staking", start_ms, end_ms
        )

    def _fetch_eth_staking_history(
        self, start_ms: int, end_ms: int
    ) -> List[Dict[str, Any]]:
        """Fetch ETH staking subscription, redemption, and interest history."""
        txs = []

        # ETH staking history (subscriptions)
        try:
            history = self.binance_client.margin_v1_get_eth_staking_eth_history_staking_history(
                startTime=start_ms, endTime=end_ms
            )
            for item in self._response_rows(history):
                timestamp = pd.to_datetime(item.get("time"), unit="ms", utc=True)
                if pd.isna(timestamp):
                    continue
                quantity = float(item.get("amount", 0.0))
                if quantity > 0:
                    txs.append(
                        {
                            "tx_type": "STAKING_SUBSCRIBE",
                            "timestamp": timestamp,
                            "source": "Binance Staking Subscription",
                            "transaction_hash": str(item.get("txnId", "")),
                            "raw_data": {
                                "symbol": "ETH",
                                "quantity": quantity,
                            },
                        }
                    )
        except Exception:
            self._record_sync_fetch_failure()

        # ETH staking redemptions
        try:
            redemptions = self.binance_client.margin_v1_get_eth_staking_eth_history_redemption_history(
                startTime=start_ms, endTime=end_ms
            )
            for item in self._response_rows(redemptions):
                timestamp = pd.to_datetime(item.get("time"), unit="ms", utc=True)
                if pd.isna(timestamp):
                    continue
                quantity = float(item.get("amount", 0.0))
                if quantity > 0:
                    txs.append(
                        {
                            "tx_type": "STAKING_REDEMPTION",
                            "timestamp": timestamp,
                            "source": "Binance Staking Redemption",
                            "transaction_hash": str(item.get("txnId", "")),
                            "raw_data": {
                                "symbol": "ETH",
                                "quantity": quantity,
                            },
                        }
                    )
        except Exception:
            self._record_sync_fetch_failure()

        # ETH staking rewards (interest)
        try:
            rewards = self.binance_client.margin_v1_get_eth_staking_eth_history_wbeth_rewards_history(
                startTime=start_ms, endTime=end_ms
            )
            for item in self._response_rows(rewards):
                timestamp = pd.to_datetime(item.get("time"), unit="ms", utc=True)
                if pd.isna(timestamp):
                    continue
                quantity = float(item.get("amount", 0.0))
                if quantity > 0:
                    txs.append(
                        {
                            "tx_type": "STAKING_INTEREST",
                            "timestamp": timestamp,
                            "source": "Binance Staking Interest",
                            "transaction_hash": str(item.get("txnId", "")),
                            "raw_data": {
                                "symbol": "ETH",
                                "quantity": quantity,
                            },
                        }
                    )
        except Exception:
            self._record_sync_fetch_failure()

        return txs

    def _fetch_sol_staking_history(
        self, start_ms: int, end_ms: int
    ) -> List[Dict[str, Any]]:
        """Fetch SOL staking subscription, redemption, and interest history."""
        txs = []

        # SOL staking history (subscriptions)
        try:
            history = self.binance_client.margin_v1_get_sol_staking_sol_history_staking_history(
                startTime=start_ms, endTime=end_ms
            )
            for item in self._response_rows(history):
                timestamp = pd.to_datetime(item.get("time"), unit="ms", utc=True)
                if pd.isna(timestamp):
                    continue
                quantity = float(item.get("amount", 0.0))
                if quantity > 0:
                    txs.append(
                        {
                            "tx_type": "STAKING_SUBSCRIBE",
                            "timestamp": timestamp,
                            "source": "Binance Staking Subscription",
                            "transaction_hash": str(item.get("txnId", "")),
                            "raw_data": {
                                "symbol": "SOL",
                                "quantity": quantity,
                            },
                        }
                    )
        except Exception:
            self._record_sync_fetch_failure()

        # SOL staking redemptions
        try:
            redemptions = self.binance_client.margin_v1_get_sol_staking_sol_history_redemption_history(
                startTime=start_ms, endTime=end_ms
            )
            for item in self._response_rows(redemptions):
                timestamp = pd.to_datetime(item.get("time"), unit="ms", utc=True)
                if pd.isna(timestamp):
                    continue
                quantity = float(item.get("amount", 0.0))
                if quantity > 0:
                    txs.append(
                        {
                            "tx_type": "STAKING_REDEMPTION",
                            "timestamp": timestamp,
                            "source": "Binance Staking Redemption",
                            "transaction_hash": str(item.get("txnId", "")),
                            "raw_data": {
                                "symbol": "SOL",
                                "quantity": quantity,
                            },
                        }
                    )
        except Exception:
            self._record_sync_fetch_failure()

        # SOL staking boost rewards (interest)
        try:
            rewards = self.binance_client.margin_v1_get_sol_staking_sol_history_boost_rewards_history(
                startTime=start_ms, endTime=end_ms
            )
            for item in self._response_rows(rewards):
                timestamp = pd.to_datetime(item.get("time"), unit="ms", utc=True)
                if pd.isna(timestamp):
                    continue
                quantity = float(item.get("amount", 0.0))
                if quantity > 0:
                    txs.append(
                        {
                            "tx_type": "STAKING_INTEREST",
                            "timestamp": timestamp,
                            "source": "Binance Staking Interest",
                            "transaction_hash": str(item.get("txnId", "")),
                            "raw_data": {
                                "symbol": "SOL",
                                "quantity": quantity,
                            },
                        }
                    )
        except Exception:
            self._record_sync_fetch_failure()

        return txs

    def _fetch_general_staking_rewards(
        self, start_ms: int, end_ms: int
    ) -> List[Dict[str, Any]]:
        """Fetch general staking rewards history (non-ETH/SOL, US only)."""
        txs = []
        if getattr(self.binance_client, "tld", "com") != "us":
            self.logger.debug(
                "Skipping general staking rewards: endpoint is only available on binance.us."
            )
            return txs

        try:
            rewards = self.binance_client.get_staking_rewards_history_us(
                startTime=start_ms, endTime=end_ms
            )
            for item in self._response_rows(rewards):
                timestamp = pd.to_datetime(item.get("time"), unit="ms", utc=True)
                if pd.isna(timestamp):
                    continue
                normalized_symbol = self.symbol_mappings.normalize_symbol(
                    item.get("asset", "").upper()
                )
                if normalized_symbol not in self.target_assets_for_sync:
                    continue
                quantity = float(item.get("amount", 0.0))
                if quantity > 0:
                    txs.append(
                        {
                            "tx_type": "STAKING_INTEREST",
                            "timestamp": timestamp,
                            "source": "Binance Staking Interest",
                            "transaction_hash": str(item.get("txnId", "")),
                            "raw_data": {
                                "symbol": normalized_symbol,
                                "quantity": quantity,
                            },
                        }
                    )
        except Exception:
            self._record_sync_fetch_failure()

        return txs

    def fetch_futures_balance(self) -> List[Dict[str, Any]]:
        """Fetches futures account balance."""
        self.logger.info("Fetching futures account balances...")
        try:
            futures_account = cast(
                List[Dict[str, Any]], self.binance_client.futures_account_balance()
            )
            return futures_account
        except BinanceAPIException as e:
            # Use our centralized error handling
            if self._handle_binance_api_exception(
                e, "fetching futures account balance"
            ):
                # For recoverable errors, try once more
                try:
                    futures_account = cast(
                        List[Dict[str, Any]],
                        self.binance_client.futures_account_balance(),
                    )
                    return futures_account
                except BinanceAPIException as e2:
                    self.logger.error(
                        f"Error fetching futures account balance after retry: {e2}"
                    )
                    return []
            # For non-recoverable errors, return empty list
            return []
        except Exception as e:
            self.logger.error(
                f"An unexpected error occurred fetching futures account balance: {e}"
            )
            return []

    def fetch_funding_balance(self) -> List[Dict[str, Any]]:
        """Fetches funding wallet balance by calling the SAPI endpoint directly."""
        self.logger.info("Fetching funding wallet balances...")
        try:
            funding_wallet = cast(
                List[Dict[str, Any]],
                self.binance_client._request_margin_api(
                    "post", "asset/get-funding-asset", signed=True, data={}
                ),
            )
            return funding_wallet
        except BinanceAPIException as e:
            # Use our centralized error handling
            if self._handle_binance_api_exception(e, "fetching funding wallet"):
                # For recoverable errors, try once more
                try:
                    funding_wallet = cast(
                        List[Dict[str, Any]],
                        self.binance_client._request_margin_api(
                            "post", "asset/get-funding-asset", signed=True, data={}
                        ),
                    )
                    return funding_wallet
                except BinanceAPIException as e2:
                    self.logger.error(
                        f"Binance API error fetching funding wallet after retry: {e2}"
                    )
                    return []
            # For non-recoverable errors, return empty list
            return []
        except Exception as e:
            self.logger.error(
                f"An unexpected error occurred fetching funding wallet: {e}"
            )
            return []

    def fetch_transfer_history(
        self,
        source_name: str,
        days_back: int = 90,
        latest_known_ts: Optional[datetime.datetime] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetches asset transfer history from Binance using the correct API endpoint.
        This covers transfers between Spot, Futures, Funding, etc.
        """
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        start_dt = now_utc - datetime.timedelta(days=days_back)
        if latest_known_ts:
            # If we have a recent timestamp, start fetching from there to be efficient
            start_dt = max(
                start_dt, latest_known_ts - datetime.timedelta(minutes=60)
            )  # 1hr buffer

        if start_dt >= now_utc:
            self.logger.debug(f"[{source_name}] History is up-to-date. Skipping fetch.")
            return []

        self.logger.info(
            f"Fetching {source_name} history from {start_dt.strftime('%Y-%m-%d')} to now..."
        )

        all_transfers = []
        processed_tran_ids = set()

        # Define transfer types that involve the main Spot wallet (only the valid ones)
        spot_wallet_transfer_out_types = {
            "MAIN_UMFUTURE",
            "MAIN_FUNDING",
            "MAIN_CMFUTURE",
            "MAIN_MARGIN",
        }
        spot_wallet_transfer_in_types = {
            "UMFUTURE_MAIN",
            "FUNDING_MAIN",
            "CMFUTURE_MAIN",
            "MARGIN_MAIN",
        }

        # Define transfer types that involve futures and funding wallets
        futures_funding_transfer_types = {
            "UMFUTURE_FUNDING",
            "FUNDING_UMFUTURE",
            "CMFUTURE_MARGIN",
            "MARGIN_CMFUTURE",
        }

        # Convert start and end times to milliseconds
        start_ms = int(start_dt.timestamp() * 1000)
        end_ms = int(now_utc.timestamp() * 1000)

        # Fetch transfers for each type separately using the correct endpoint
        transfer_types_to_check = list(
            spot_wallet_transfer_out_types
            | spot_wallet_transfer_in_types
            | futures_funding_transfer_types
        )

        self.logger.debug(
            f"Checking {len(transfer_types_to_check)} transfer types: {transfer_types_to_check}"
        )

        for transfer_type in transfer_types_to_check:
            try:
                self.logger.debug(f"Fetching transfers of type: {transfer_type}")

                # Fetch transfers using the correct endpoint
                # We'll fetch in batches of 100 until we get all transfers or reach the time limit
                current_page = 1
                PAGE_SIZE = 100

                while True:
                    transfer_history = self.binance_client._request_margin_api(
                        "get",
                        "asset/transfer",
                        signed=True,
                        data={
                            "type": transfer_type,
                            "startTime": start_ms,
                            "endTime": end_ms,
                            "current": current_page,
                            "size": PAGE_SIZE,
                        },
                    )

                    transfers = transfer_history.get("rows", [])
                    self.logger.debug(
                        f"  -> Page {current_page}: Found {len(transfers)} transfers"
                    )

                    if not transfers:
                        break

                    for transfer in transfers:
                        tran_id = transfer.get("tranId")
                        if tran_id in processed_tran_ids:
                            continue
                        processed_tran_ids.add(tran_id)

                        # Check if this transfer is within our time range
                        timestamp_ms = transfer.get("timestamp")
                        timestamp = pd.to_datetime(timestamp_ms, unit="ms", utc=True)

                        # Stop if we find a transaction we've already processed
                        if latest_known_ts and timestamp <= latest_known_ts:
                            self.logger.debug(
                                f"Reached last known transaction timestamp ({latest_known_ts}). Stopping fetch for {transfer_type}."
                            )
                            break

                        # Skip if timestamp is outside our range
                        if timestamp < start_dt or timestamp > now_utc:
                            continue

                        asset = transfer.get("asset")
                        amount = transfer.get("amount", 0)
                        status = transfer.get("status", "")

                        # Skip unconfirmed transfers
                        if status != "CONFIRMED":
                            self.logger.debug(
                                f"  -> Skipping unconfirmed transfer {tran_id} with status: {status}"
                            )
                            continue

                        # Determine transaction type
                        tx_type = None
                        if transfer_type in spot_wallet_transfer_out_types:
                            tx_type = "TRANSFER_OUT"
                            self.logger.debug("  -> Identified as SPOT OUT transfer")
                        elif transfer_type in spot_wallet_transfer_in_types:
                            tx_type = "TRANSFER_IN"
                            self.logger.debug("  -> Identified as SPOT IN transfer")

                        normalized_symbol = self.symbol_mappings.normalize_symbol(
                            asset.upper()
                        )
                        self.logger.debug(
                            f"  -> Normalized symbol: {normalized_symbol}"
                        )

                        if normalized_symbol not in self.target_assets_for_sync:
                            self.logger.debug(
                                f"  -> Skipping transfer of {normalized_symbol} - not in target assets: {self.target_assets_for_sync}"
                            )
                            continue

                        self.logger.debug(
                            f"  -> Adding transfer: {tx_type} {normalized_symbol} {amount}"
                        )

                        all_transfers.append(
                            {
                                "tx_type": tx_type,
                                "timestamp": timestamp,
                                "source": f"Binance Transfer ({transfer_type})",
                                "transaction_hash": f"transfer_{tran_id}",
                                "raw_data": {
                                    "symbol": normalized_symbol,
                                    "quantity": float(amount),
                                    "notes": f"Transfer type: {transfer_type}",
                                },
                            }
                        )

                    # Check if we have more pages
                    if len(transfers) < PAGE_SIZE:
                        break
                    current_page += 1

                time.sleep(0.1)  # Small delay between API calls to be polite

            except BinanceAPIException as e:
                self._record_sync_fetch_failure()
                if self._handle_binance_api_exception(
                    e, f"fetching {transfer_type} transfers"
                ):
                    self.logger.warning(
                        f"Recoverable error fetching {transfer_type}, continuing with other types."
                    )
                    continue
                else:
                    self.logger.error(
                        f"Non-recoverable error fetching {transfer_type} transfers. Stopping."
                    )
                    break
            except Exception as e:
                self._record_sync_fetch_failure()
                self.logger.error(
                    f"Unexpected error fetching {transfer_type} transfers: {e}",
                    exc_info=True,
                )
                continue

        self.logger.info(
            f"Transfer history fetch complete. Found {len(all_transfers)} relevant transfer transactions."
        )
        return all_transfers

    def _resync_time(self):
        """Synchronize local time with Binance server."""
        try:
            self.logger.info(
                "Re-synchronizing time with Binance server for fresh data..."
            )
            server_time = self.binance_client.get_server_time()["serverTime"]
            local_time = int(time.time() * 1000)
            time_offset = server_time - local_time
            self.binance_client.timestamp_offset = time_offset
            self.logger.info(
                f"Time re-synchronized for balance fetch. Offset: {time_offset}ms."
            )
        except Exception as e:
            self.logger.error(f"Failed to sync time with Binance: {e}", exc_info=True)
