/**
 * TypeScript Data Models & DTOs for MaBuy Mobile Client.
 * Synchronized with FastAPI Mobile Gateway (/api/v1/mobile).
 */

export interface DashboardData {
  status: string;
  timestamp: string;
  fund_name: string;
  account_source: 'PAPER' | 'BINANCE_REST_LIVE' | 'UNAVAILABLE' | 'NO_DATA';
  // null = the server has no value; show a dash, never an example number
  balance_usd: number | null;
  equity_usd: number | null;
  free_margin_usd: number | null;
  pnl: {
    daily_usd: number | null;
    daily_percent: number | null;
    unrealized_usd: number | null;
    total_realized_usd: number | null;
    win_rate_pct: number | null;
    closed_trades_sample: number;
  };
  risk: {
    margin_ratio: number | null;
    risk_level: 'NORMAL' | 'ELEVATED' | null;
    active_positions_count: number;
    circuit_breaker: string;
    liquidation_protection_buffer: string | null;
  };
  gateways_summary: {
    online: number;
    total: number;
    all_gates_passed: boolean;
    status: string;
  };
}

export interface GateInfo {
  id: string;
  name: string;
  status: 'ONLINE' | 'ACTIVE' | 'STANDBY' | 'OFFLINE';
  mode: string;
  details?: string;
}

export interface GatewaysResponse {
  status: string;
  timestamp: string;
  total_active: number;
  total_configured: number;
  gates: GateInfo[];
}

export interface PositionItem {
  position_id: string;
  exchange: string;
  symbol: string;
  side: 'LONG' | 'SHORT';
  size: number;
  entry_price: number;
  mark_price: number | null;
  unrealized_pnl: number | null;
  pnl_pct: number | null;
  leverage: number | null;
  liquidation_price: number | null;
  liquidation_distance_pct: number | null;
}

export interface PositionsResponse {
  status: string;
  timestamp: string;
  total_open: number;
  positions: PositionItem[];
}

export interface SignalItem {
  id: number;
  time: string;
  symbol: string;
  direction: 'BULLISH' | 'BEARISH';
  confidence_pct: number;
  entry_price: number;
  exit_price?: number;
  pnl_usd?: number;
  pnl_formatted: string;
  status: 'OPEN' | 'CLOSED' | 'CANCELLED';
  close_reason?: string;
  hash_short: string;
  full_hash: string;
}

export interface SignalsResponse {
  status: string;
  timestamp: string;
  count: number;
  signals: SignalItem[];
}

export interface RiskMatrixResponse {
  status: string;
  timestamp: string;
  funding_rates: Record<string, { rate_8h_pct: string | null; regime: string | null }>;
  hurst_regimes: Record<string, { hurst: number | null; regime: string | null; min_conf_required: string }>;
  cross_asset_correlation: {
    BTC_ETH: number | null;
    BTC_SOL: number | null;
    max_same_direction_limit: number;
  };
  circuit_breaker: {
    status: string;
    reason: string | null;
    cooldown_remaining_sec: number | null;
    cooling_off: boolean;
  };
}

export interface EmergencyKillResponse {
  status: string;
  operation_id: string;
  timestamp: string;
  action: string;
  scope: string;
  cancelled_orders_count: number;
  closed_positions_count: number;
  errors: string[];
  message: string;
}

export interface StreamMessage {
  type: 'heartbeat' | 'pnl' | 'alert' | 'position_update';
  sequence: number;
  timestamp: string;
  data: any;
}
