from pydantic import BaseModel, Field
from typing import List

class OptimizeRequest(BaseModel):
    tickers: List[str] = Field(..., example=["AAPL", "MSFT", "TLT"])
    max_weight: float = Field(0.10, ge=0, le=1.0)
    method: str = Field("sharpe", description="Optimization target: 'sharpe', 'equal', 'min_vol', 'erc'")

class RiskRequest(BaseModel):
    tickers: List[str]
    weights: List[float]

class SimulateRequest(BaseModel):
    tickers: List[str]
    weights: List[float]
    horizon_days: int = 252
    capital: float = 10000.0
    simulations: int = 10000

class BacktestRequest(BaseModel):
    tickers: List[str]
    weights: List[float]
    capital: float = 10000.0
    benchmark: str = "CW8.PA"
    period: str = "5y" 

class HistoryRequest(BaseModel):
    tickers: List[str]
    period: str = "5y"