"""Centralized configuration for data fetching, fees, and backtesting."""

from pathlib import Path

from pydantic import BaseModel, Field


class ExchangeConfig(BaseModel):
    exchange_id: str = Field(default="binance", description="ccxt exchange identifier")
    sandbox: bool = Field(default=False, description="Use exchange testnet/sandbox if supported")
    rate_limit: bool = Field(default=True, description="Enable ccxt built-in rate limiter")
    proxy: str | None = Field(default=None, description="Optional HTTP/HTTPS proxy URL")


class FeeConfig(BaseModel):
    maker_fee: float = Field(default=0.0002, ge=0.0, description="Maker fee rate (e.g. 0.02%)")
    taker_fee: float = Field(default=0.0005, ge=0.0, description="Taker fee rate (e.g. 0.05%)")
    slippage: float = Field(default=0.0002, ge=0.0, description="Estimated slippage per leg")


class QuantConfig(BaseModel):
    data_dir: Path = Field(default=Path("data/raw"))
    exchange: ExchangeConfig = Field(default_factory=ExchangeConfig)
    fees: FeeConfig = Field(default_factory=FeeConfig)
