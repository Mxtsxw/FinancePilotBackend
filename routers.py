from fastapi import APIRouter
import numpy as np
from schemas import OptimizeRequest, RiskRequest, SimulateRequest, BacktestRequest, HistoryRequest
from services import fetch_market_data, get_asset_history, perform_optimization, get_asset_info, run_backtest

router = APIRouter()

@router.get("/asset/{ticker}")
def get_asset(ticker: str):
    return get_asset_info(ticker)

@router.post("/optimize")
def optimize(req: OptimizeRequest):
    weights, sharpe_ratio = perform_optimization(req.tickers, req.max_weight, req.method)
    return {
        "optimal_weights": dict(zip(req.tickers, weights.round(4))),
        "sharpe_ratio": round(float(sharpe_ratio), 4)
    }

@router.post("/risk")
def risk_analysis(req: RiskRequest):
    returns, _, _, benchmark_returns = fetch_market_data(req.tickers, include_benchmark=True)
    portfolio_returns = returns.dot(req.weights)
    
    var_95 = float(np.percentile(portfolio_returns, 5))
    cvar_95 = float(portfolio_returns[portfolio_returns <= var_95].mean())
    
    cumulative_returns = (1 + portfolio_returns).cumprod()
    max_drawdown = float(((cumulative_returns - cumulative_returns.cummax()) / cumulative_returns.cummax()).min())
    
    # Sortino Calculation
    rf_daily = 0.02 / 252
    excess_returns = portfolio_returns - rf_daily
    downside_returns = excess_returns[excess_returns < 0]
    downside_deviation = float(np.sqrt(np.mean(downside_returns**2))) * np.sqrt(252)
    annualized_return = float(portfolio_returns.mean() * 252)
    sortino = round((annualized_return - 0.02) / downside_deviation, 4) if downside_deviation > 0 else 0.0
    
    # Beta Calculation
    cov_matrix_pb = np.cov(portfolio_returns, benchmark_returns)
    beta = float(cov_matrix_pb[0, 1] / cov_matrix_pb[1, 1])
    
    # Correlation Matrix
    corr_matrix = returns.corr().round(4).values.tolist()
    
    return {
        "VaR_95": round(var_95, 4),
        "CVaR_95": round(cvar_95, 4),
        "Max_Drawdown": round(max_drawdown, 4),
        "Sortino": sortino,
        "Beta": round(beta, 4),
        "correlationMatrix": corr_matrix
    }

@router.post("/simulate")
def simulation(req: SimulateRequest):
    _, mean_returns, cov_matrix = fetch_market_data(req.tickers)
    port_mean = np.sum(mean_returns * req.weights)
    port_std = np.sqrt(np.dot(np.array(req.weights).T, np.dot(cov_matrix, req.weights)))
    
    daily_mean = port_mean / 252
    daily_std = port_std / np.sqrt(252)
    
    # Génération des 10 000 chemins sur 252 jours
    random_shocks = np.random.normal(daily_mean, daily_std, (req.horizon_days, req.simulations))
    price_paths = req.capital * np.exp(np.cumsum(random_shocks, axis=0))
    
    # NOUVEAU : Calcul des percentiles pour CHAQUE jour (axe=1)
    p5_path = np.percentile(price_paths, 5, axis=1).tolist()
    p50_path = np.percentile(price_paths, 50, axis=1).tolist()
    p95_path = np.percentile(price_paths, 95, axis=1).tolist()
    
    # NOUVEAU : On isole 5 trajectoires aléatoires complètes pour l'effet "Spaghetti"
    sample_paths = price_paths[:, :5].T.tolist()
    
    return {
        "days": list(range(1, req.horizon_days + 1)),
        "p5_path": p5_path,
        "p50_path": p50_path,
        "p95_path": p95_path,
        "sample_paths": sample_paths
    }

@router.post("/backtest")
def backtest(req: BacktestRequest):
    return run_backtest(
        tickers=req.tickers, 
        weights=req.weights, 
        benchmark=req.benchmark, 
        capital=req.capital,
        period=req.period
    )

@router.post("/history")
def history(req: HistoryRequest):
    return get_asset_history(req.tickers, req.period)