"""Response models for the remaining screens.

Optional[float] throughout means genuinely unknown. Nothing here substitutes
zero for a missing figure -- that distinction is the whole point of this UI.
"""

from typing import Any, Optional

from pydantic import BaseModel, Field

from api.schemas.system import Staleness


class SnapshotPoint(BaseModel):
    timestamp: Optional[str]
    total_value_usd: Optional[float]
    total_cost_basis_usd: Optional[float]
    unrealized_pl_usd: Optional[float]
    unrealized_pl_percent: Optional[float]


class OverviewResponse(BaseModel):
    has_data: bool
    points: list[SnapshotPoint]
    staleness: Staleness


class AssetTransaction(BaseModel):
    timestamp: Optional[str]
    type: str
    quantity: Optional[float]
    price_usd: Optional[float]
    value_usd: Optional[float]
    source: Optional[str]
    notes: Optional[str]


class AssetDetailResponse(BaseModel):
    symbol: str
    found: bool = Field(
        description="False when the symbol is not held and has no history"
    )
    total_quantity: Optional[float] = None
    current_price: Optional[float] = None
    value_usd: Optional[float] = None
    average_cost_basis: Optional[float] = None
    cost_basis_total: Optional[float] = None
    unrealized_pl_usd: Optional[float] = None
    unrealized_pl_percent: Optional[float] = None
    price_unavailable: bool = False
    is_core: bool = False
    target_allocation_pct: Optional[float] = None
    transactions: list[AssetTransaction] = []
    staleness: Staleness


class TransactionRow(BaseModel):
    """One transaction across all assets, for the global trade log."""

    timestamp: Optional[str]
    symbol: str
    type: str
    quantity: Optional[float]
    price_usd: Optional[float]
    value_usd: Optional[float]
    fee_usd: Optional[float]
    source: Optional[str]
    notes: Optional[str]


class TransactionsResponse(BaseModel):
    has_data: bool
    count: int
    rows: list[TransactionRow] = []
    staleness: Staleness


class RealizedGainRow(BaseModel):
    """One taxable event (a SELL/WITHDRAWAL) priced against its FIFO lots."""

    date: Optional[str]
    year: Optional[int]
    symbol: str
    quantity: Optional[float]
    proceeds_usd: Optional[float]
    cost_basis_usd: Optional[float]
    gain_usd: Optional[float]
    # Economic kind of the disposal (TRADE, CONVERT, EARN, CASHOUT, OTHER).
    kind: str = "OTHER"


class RealizedGainSummary(BaseModel):
    """Per-asset roll-up of realized gains."""

    symbol: str
    total_gain_usd: Optional[float]
    total_proceeds_usd: Optional[float]
    total_cost_basis_usd: Optional[float]


# Display labels for disposal kinds. The backend owns these strings so every
# surface (React now, Streamlit later) describes a kind identically.
DISPOSAL_KIND_LABELS = {
    "TRADE": "Trades",
    "CONVERT": "Conversions",
    "EARN": "Earn moves",
    "CASHOUT": "Cash-outs",
    "OTHER": "Other",
}


class RealizedKindSummary(BaseModel):
    """Realized gains rolled up by economic kind of disposal."""

    kind: str
    label: str
    event_count: int
    total_gain_usd: Optional[float]
    total_proceeds_usd: Optional[float]
    total_cost_basis_usd: Optional[float]


class RealizedResponse(BaseModel):
    # False when there are no transactions at all; has_data True with an empty
    # rows list is the distinct, legitimate "no taxable events yet" state.
    has_data: bool
    rows: list[RealizedGainRow] = []
    by_asset: list[RealizedGainSummary] = []
    by_kind: list[RealizedKindSummary] = []
    total_gain_usd: Optional[float] = None
    total_proceeds_usd: Optional[float] = None
    total_cost_basis_usd: Optional[float] = None
    staleness: Staleness


class AnalysisState(BaseModel):
    """Wrapper for every live analysis: the result plus how it is doing."""

    has_data: bool
    is_running: bool
    error: Optional[str] = Field(
        None,
        description="Last failure. Present means the figures shown are the "
        "previous run's, not this one's.",
    )
    staleness: Staleness


class RebalanceSuggestion(BaseModel):
    symbol: str
    action: Optional[str] = None
    current_value_usd: Optional[float] = None
    current_allocation_pct: Optional[float] = None
    target_allocation_pct: Optional[float] = None
    drift_pct: Optional[float] = None
    action_amount_usd: Optional[float] = None
    action_quantity: Optional[float] = None
    reason: Optional[str] = None
    raw: dict[str, Any] = Field(
        default_factory=dict,
        description="Every column the core returned, so a field this schema does "
        "not model yet is visible rather than silently dropped.",
    )


class RebalanceResponse(AnalysisState):
    suggestions: list[RebalanceSuggestion] = []


class BacktestDefaultsRequest(BaseModel):
    """Values from a finished backtest that should become the live defaults.

    The backtest window and starting capital are deliberately absent: they are
    run-specific, while the allocation, thresholds and frequency affect live
    rebalancing.
    """

    allocation: Optional[dict[str, float]] = Field(
        default=None,
        description="Target allocation as fractions. Omit to keep the current one.",
    )
    frequency: str
    majors_drift: float = Field(ge=1.0, le=20.0)
    alts_drift: float = Field(ge=1.0, le=20.0)
    majors_sell: float = Field(ge=0.1, le=2.0)
    majors_buy: float = Field(ge=0.1, le=2.0)
    alts_sell: float = Field(ge=0.1, le=2.0)
    alts_buy: float = Field(ge=0.1, le=2.0)
    suppress_bear: bool


class BacktestDefaultsResponse(BaseModel):
    saved: bool
    target_allocation: dict[str, float]
    rebalance_technical: dict[str, Any]
    frequency: str
    message: Optional[str] = None


class ProfitOpportunityOut(BaseModel):
    symbol: str
    unrealized_gain_usd: Optional[float] = None
    unrealized_gain_pct: Optional[float] = None
    opportunity_score: Optional[float] = None
    rsi_score: Optional[float] = None
    pl_score: Optional[float] = None
    resistance_score: Optional[float] = None
    market_context_score: Optional[float] = None
    current_price: Optional[float] = None
    support_level: Optional[float] = None
    resistance_level: Optional[float] = None
    reasons: list[str] = []


class ProfitResponse(AnalysisState):
    opportunities: list[ProfitOpportunityOut] = []


class DcaAllocation(BaseModel):
    symbol: str
    amount_usd: float
    quantity: Optional[float] = None
    current_allocation_pct: Optional[float] = None
    target_allocation_pct: Optional[float] = None


class DcaResponse(AnalysisState):
    available_usdt: Optional[float] = None
    spot_usdt: Optional[float] = None
    earn_usdt: Optional[float] = None
    minimum_trade_usd: float = 5.0


class DcaPreviewRequest(BaseModel):
    amount_usd: float
    strategy: str = Field(
        "target_weight", description="'proportional' or 'target_weight'"
    )


class DcaPreviewResponse(BaseModel):
    strategy: str
    amount_usd: float
    valid: bool
    message: Optional[str] = None
    allocations: list[DcaAllocation] = []


class CompletionRow(BaseModel):
    symbol: str
    target_allocation_pct: float
    target_value_usd: float
    # None, not zero, when the holding exists but could not be priced.
    current_value_usd: Optional[float] = None
    need_usd: float


class CompletionResponse(BaseModel):
    """No-sell completion plan. Computed on read, so like DcaPreviewResponse
    it carries its own validity instead of AnalysisState staleness."""

    valid: bool
    message: Optional[str] = None
    anchor_symbol: Optional[str] = None
    implied_total_usd: Optional[float] = None
    additional_total_usd: float = 0.0
    rows: list[CompletionRow] = []


class IndicatorRow(BaseModel):
    symbol: str
    price: Optional[float] = None
    rsi: Optional[float] = None
    sma_short: Optional[float] = None
    sma_long: Optional[float] = None
    support: Optional[float] = None
    resistance: Optional[float] = None
    conditions: list[str] = []


class TechnicalResponse(AnalysisState):
    timeframes: dict[str, list[IndicatorRow]] = {}
    bear_market: Optional[bool] = Field(
        None, description="BTC below SMA200. None when the report is unavailable."
    )


class IndicatorPoint(BaseModel):
    date: str
    close: Optional[float] = None
    sma_short: Optional[float] = None
    sma_long: Optional[float] = None
    rsi: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None


class IndicatorsResponse(BaseModel):
    has_data: bool
    is_running: bool
    error: Optional[str] = None
    staleness: Staleness
    symbol: str
    timeframe: str
    points: list[IndicatorPoint] = []


class BacktestPoint(BaseModel):
    date: str
    value_usd: Optional[float] = None


class BacktestResponse(BaseModel):
    available: bool
    message: Optional[str] = None
    points: list[BacktestPoint] = []


class ExportFile(BaseModel):
    name: str
    path: str
    size_bytes: int
    modified: str


class ReportsResponse(BaseModel):
    files: list[ExportFile] = []
    export_dir: str


class BackupInfo(BaseModel):
    name: str
    size_bytes: int
    modified: str


class BackupCreateResponse(BaseModel):
    created: bool
    name: Optional[str] = None
    path: Optional[str] = None
    error: Optional[str] = None


class ProfitTakingSettings(BaseModel):
    enabled: bool
    min_opportunity_score: float
    min_unrealized_gain_pct: float
    min_unrealized_gain_usd: float
    max_gain_take_pct: float
    default_take_percentage: float


class TrendAnalyzerSettings(BaseModel):
    rsi_period: int
    rsi_oversold: float
    rsi_overbought: float
    cryptocurrencies: list[str]


# Mirror the Streamlit settings page exactly: freq_options (settings_page.py),
# LOG_LEVELS, the lookback_types keys, the logging file fallback, and the
# timeframe fallback windows (10/30 when a timeframe block is absent).
FREQUENCIES = ("daily", "weekly", "biweekly", "monthly", "quarterly")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
LOOKBACK_KEYS = (
    "trades",
    "deposits",
    "withdrawals",
    "p2p_buys",
    "internal_transfers",
    "spot_futures_transfers",
    "spot_convert_history",
    "simple_earn_rewards",
    "simple_earn_subscriptions",
    "simple_earn_redemptions",
    "dividend_history",
    "staking_history",
)


class AutomationSettings(BaseModel):
    dca_frequency: str = "monthly"
    rebalancing_frequency: str = "weekly"
    auto_sync_enabled: bool = False
    auto_sync_interval_minutes: int = 5


class ApiSettings(BaseModel):
    coingecko_timeout: float = 30
    binance_timeout: float = 60
    binance_recv_window: int = 20000
    binance_delay_ms: float = 500
    coingecko_delay_ms: float = 1500


class LoggingSettings(BaseModel):
    level: str = "INFO"
    file_enabled: bool = True
    file_path: str = "logs/portfolio_tracker.log"
    console_enabled: bool = True


class TimeframeWindows(BaseModel):
    period: str = "90d"
    sma_short_window: int
    sma_long_window: int


class TrendTimeframes(BaseModel):
    long_term: TimeframeWindows
    swing: TimeframeWindows
    day: TimeframeWindows


class LogPreviewResponse(BaseModel):
    path: str
    lines: list[str] = []
    truncated: bool = False
    total_lines: int = 0


class SettingsResponse(BaseModel):
    minimum_trade_usd: float
    testnet_mode: bool
    live_trading_enabled: bool
    profit_taking: ProfitTakingSettings
    p2p_fiat_currency: str
    crypto_quotes: list[str]
    stablecoin_symbols: list[str]
    tracked_symbols: list[str]
    trend_analyzer: TrendAnalyzerSettings
    cleanup_days: int
    automation: AutomationSettings
    apis: ApiSettings
    history_lookback_days: dict[str, int]
    logging: LoggingSettings
    trend_timeframes: TrendTimeframes


class SettingsUpdate(BaseModel):
    # A partial patch: only the fields present are changed. Every value is
    # validated before it touches the config.
    minimum_trade_usd: Optional[float] = None
    testnet_mode: Optional[bool] = None
    live_trading_enabled: Optional[bool] = None
    profit_taking: Optional[ProfitTakingSettings] = None
    p2p_fiat_currency: Optional[str] = None
    crypto_quotes: Optional[list[str]] = None
    stablecoin_symbols: Optional[list[str]] = None
    tracked_symbols: Optional[list[str]] = None
    trend_analyzer: Optional[TrendAnalyzerSettings] = None
    cleanup_days: Optional[int] = None
    automation: Optional[AutomationSettings] = None
    apis: Optional[ApiSettings] = None
    history_lookback_days: Optional[dict[str, int]] = None
    logging: Optional[LoggingSettings] = None
    trend_timeframes: Optional[TrendTimeframes] = None


class TrackedCandidatesResponse(BaseModel):
    symbols: list[str] = Field(
        default_factory=list,
        description="Every symbol the track list could name: stored list, "
        "targets, stables, and both metrics caches, sorted.",
    )
    core: list[str] = Field(
        default_factory=list,
        description="The automatic set (target allocation): what an empty "
        "list means on testnet.",
    )
    stored: list[str] = Field(
        default_factory=list,
        description="What is saved right now (may be empty for automatic).",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Targets missing coverage elsewhere: not tracked (never "
        "priced, hidden from reads) or without a trend ticker "
        "(skipped in Rebalancing suggestions).",
    )


class GenerateExportRequest(BaseModel):
    data_type: str  # transactions | holdings
    format: str  # csv | excel


class GenerateExportResponse(BaseModel):
    name: str
    path: str


class SummaryExportRequest(BaseModel):
    format: str  # csv | excel | html


class TrendExportRequest(BaseModel):
    timeframe: str  # long_term | swing | day
    format: str  # csv | json | html


class RealizedExportRequest(BaseModel):
    format: str  # csv | excel


class PreviewResponse(BaseModel):
    name: str
    lines: list[str] = []
    truncated: bool = False
    total_lines: int = 0
    # text: first lines as-is. table: tabular exports (CSV/spreadsheets) as
    # columns plus rows -- parsed server-side so quoted commas survive.
    # html/json/image: rendered by the viewer, not read as source. image
    # keeps lines empty so binary bytes never reach the page as mojibake.
    kind: str = "text"
    columns: list[str] = []
    rows: list[list[Any]] = []
    image_url: Optional[str] = None


class DeleteExportRequest(BaseModel):
    name: str
    confirm: bool = False


class DeleteExportResponse(BaseModel):
    deleted: bool
    name: Optional[str] = None
    error: Optional[str] = None


class TradeExecuteRequest(BaseModel):
    trade_type: str  # BUY or SELL
    symbol: str
    amount: float
    # True: amount is USDT to spend/receive. False: amount is the base coin qty.
    is_quote_qty: bool = True
    # Belt-and-suspenders on top of the testnet gate: the caller must say yes.
    confirm: bool = False


class TradeExecuteResponse(BaseModel):
    success: bool
    testnet: bool
    messages: list[str] = []
    errors: list[str] = []


class ExecuteSelectionRequest(BaseModel):
    confirm: bool = False
    # The subset of symbols to act on. None or empty means every actionable row.
    symbols: Optional[list[str]] = None


class DcaExecuteRequest(BaseModel):
    confirm: bool = False
    strategy: str = "target_weight"
    # Each trade: {"asset": symbol, "amount": usd}. Built from the DCA preview.
    trades: list[dict] = []


class TransferRequest(BaseModel):
    confirm: bool = False
    asset: str
    amount: float
    from_wallet: str
    to_wallet: str


class RedeemRequest(BaseModel):
    confirm: bool = False
    asset: str
    amount: float


class SnapshotRow(BaseModel):
    timestamp: Optional[str]
    total_value_usd: Optional[float]
    total_cost_basis_usd: Optional[float]
    unrealized_pl_usd: Optional[float]
    unrealized_pl_percent: Optional[float]


class SnapshotsResponse(BaseModel):
    count: int
    rows: list[SnapshotRow] = []


class SnapshotDeleteRequest(BaseModel):
    confirm: bool = False
    timestamp: Optional[str] = None
    total_value_usd: Optional[float] = None
    total_cost_basis_usd: Optional[float] = None
    unrealized_pl_usd: Optional[float] = None
    unrealized_pl_percent: Optional[float] = None


class SnapshotDeleteResponse(BaseModel):
    deleted: int
    error: Optional[str] = None


class CleanupStatsResponse(BaseModel):
    cleanup_days: int
    enabled: bool
    stats: dict = {}


class CleanupRequest(BaseModel):
    confirm: bool = False


class CleanupResponse(BaseModel):
    success: bool
    message: Optional[str] = None
    error: Optional[str] = None


class ImportResponse(BaseModel):
    success: bool
    rows_affected: int = 0
    error: Optional[str] = None


class RestoreRequest(BaseModel):
    name: str


class RestoreResponse(BaseModel):
    restored: bool
    name: str
    # The snapshot of the pre-restore database, so the operation is reversible.
    safety_backup: Optional[str] = None
    error: Optional[str] = None


class TargetAllocationRequest(BaseModel):
    # Weights are fractions (0.35 == 35%), matching how the config stores them
    # and how GET /system/health returns them. The UI edits percentages and
    # converts on the way in.
    allocation: dict[str, float]


class TargetAllocationResponse(BaseModel):
    allocation: dict[str, float]
    sum: float
    # A target that does not sum to 1.0 skews every rebalance, so it is flagged
    # rather than silently accepted.
    sums_to_one: bool


class SystemHealthResponse(BaseModel):
    environment_label: str
    is_testnet: bool
    database_path: str
    database_exists: bool
    database_size_bytes: int
    transaction_count: int
    asset_count: int
    snapshot_count: int
    live_trading_enabled: bool
    minimum_trade_usd: float
    target_allocation: dict[str, float]
    backups: list[BackupInfo] = []
    metrics_cache_age_seconds: Optional[float] = None
    binance_configured: bool


class BackupDeleteRequest(BaseModel):
    name: str
    confirm: bool = False


class BackupDeleteResponse(BaseModel):
    deleted: bool
    name: Optional[str] = None
    error: Optional[str] = None


class SnapshotSaveResponse(BaseModel):
    saved: bool
    timestamp: Optional[str] = None
    error: Optional[str] = None


class ResourcesResponse(BaseModel):
    app_version: Optional[str] = None
    python_version: str = ""
    cpu_percent: Optional[float] = None
    ram_percent: Optional[float] = None
    ram_used_gb: Optional[float] = None
    disk_percent: Optional[float] = None


class ConnectionStatus(BaseModel):
    ok: bool
    detail: Optional[str] = None


class ConnectionsResponse(BaseModel):
    binance: ConnectionStatus
    coingecko: ConnectionStatus
    btc_price_usd: Optional[float] = None
