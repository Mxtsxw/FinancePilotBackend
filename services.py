import yfinance as yf
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from fastapi import HTTPException

def get_asset_info(ticker: str):
    try:
        info = yf.Ticker(ticker).info
        name = info.get('shortName', ticker)
        
        # 1. Téléchargement des données brutes
        raw_data = yf.download(ticker, period="5y")
        
        # 2. Vérification de sécurité
        if raw_data.empty:
            raise ValueError(f"Aucune donnée de prix trouvée pour {ticker}.")
            
        # 3. Extraction robuste avec fallback
        if 'Adj Close' in raw_data:
            data = raw_data['Adj Close']
        elif 'Close' in raw_data:
            data = raw_data['Close']
        else:
            raise ValueError("Colonnes de prix introuvables.")
            
        returns = data.pct_change().dropna()
        ann_return = float(returns.mean() * 252)
        ann_vol = float(returns.std() * np.sqrt(252))
        
        return {
            "id": ticker,
            "name": name,
            "return": round(ann_return, 4),
            "vol": round(ann_vol, 4)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur YFinance sur {ticker}: {str(e)}")

def fetch_market_data(tickers: list[str], period="5y", include_benchmark=False):
    try:
        target_tickers = list(set(tickers + (['SPY'] if include_benchmark else [])))
        raw_data = yf.download(target_tickers, period=period)
        
        if raw_data.empty:
            raise ValueError("Aucune donnée trouvée pour ces tickers.")
        
        # Extraction robuste pour requêtes multiples
        try:
            data = raw_data['Adj Close']
        except KeyError:
            try:
                data = raw_data['Close']
            except KeyError:
                raise ValueError("Impossible d'extraire les prix (Adj Close / Close absents).")
        
        # Formatage si un seul ticker est renvoyé
        if isinstance(data, pd.Series):
            data = data.to_frame(name=target_tickers[0])
            
        returns = data.pct_change().dropna()
        
        if include_benchmark:
            benchmark_returns = returns['SPY'] if 'SPY' in returns.columns else pd.Series(0, index=returns.index)
            # Sécurisation de l'indexation
            portfolio_returns = returns[tickers]
            mean_returns = portfolio_returns.mean() * 252
            cov_matrix = portfolio_returns.cov() * 252
            return portfolio_returns, mean_returns, cov_matrix, benchmark_returns
        else:
            portfolio_returns = returns[tickers]
            mean_returns = portfolio_returns.mean() * 252
            cov_matrix = portfolio_returns.cov() * 252
            return portfolio_returns, mean_returns, cov_matrix
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur YFinance: {str(e)}")

def perform_optimization(tickers, max_weight, method="sharpe"):
    _, mean_returns, cov_matrix = fetch_market_data(tickers)
    num_assets = len(tickers)
    
    if method == "equal":
        weights = np.array([1.0 / num_assets] * num_assets)
    else:
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0.0, max_weight) for _ in range(num_assets))
        init_guess = num_assets * [1. / num_assets]

        if method == "min_vol":
            def min_vol_objective(w, cov):
                return np.sqrt(np.dot(w.T, np.dot(cov, w)))
            
            res = minimize(min_vol_objective, init_guess, args=(cov_matrix.values,), method='SLSQP', bounds=bounds, constraints=constraints)
            weights = res.x
            
        elif method == "erc":
            def erc_objective(w, cov):
                port_vol = np.sqrt(np.dot(w.T, np.dot(cov, w)))
                # Contribution Marginale au Risque (MRC)
                mrc = np.dot(cov, w) / port_vol
                # Contribution au Risque (RC)
                rc = w * mrc
                # Cible : chaque actif contribue à parts égales
                target_rc = port_vol / len(w)
                # Minimisation de l'écart au carré (multiplié par 1000 pour la convergence du solveur)
                return np.sum(np.square(rc - target_rc)) * 1000
                
            res = minimize(erc_objective, init_guess, args=(cov_matrix.values,), method='SLSQP', bounds=bounds, constraints=constraints)
            weights = res.x
            
        elif method == "sharpe": # sharpe
            def negative_sharpe(w, means, cov, rf=0.02):
                p_ret = np.sum(means * w)
                p_vol = np.sqrt(np.dot(w.T, np.dot(cov, w)))
                return -(p_ret - rf) / p_vol
                
            res = minimize(negative_sharpe, init_guess, args=(mean_returns.values, cov_matrix.values), method='SLSQP', bounds=bounds, constraints=constraints)
            weights = res.x

        else:
            raise ValueError("Méthode d'optimisation inconnue. Choisissez 'sharpe', 'equal', 'min_vol' ou 'erc'.")

    # Validation et calcul des métriques finales
    p_ret = np.sum(mean_returns * weights)
    p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe_ratio = (p_ret - 0.02) / p_vol if p_vol > 0 else 0.0

    return weights, sharpe_ratio

def run_backtest(tickers: list[str], weights: list[float], benchmark: str, capital: float, period: str):
    try:
        all_tickers = list(set(tickers + [benchmark]))
        raw_data = yf.download(all_tickers, period=period)

        if raw_data.empty:
            raise ValueError("Aucune donnée trouvée.")

        if 'Adj Close' in raw_data:
            data = raw_data['Adj Close']
        elif 'Close' in raw_data:
            data = raw_data['Close']
        else:
            raise ValueError("Colonnes de prix introuvables.")
        
        if isinstance(data, pd.Series):
            data = data.to_frame(name=all_tickers[0])
            
        data = data.ffill().dropna()
        returns = data.pct_change().dropna()
        
        if len(tickers) == 1:
            port_returns = returns[tickers[0]] * weights[0]
        else:
            port_returns = returns[tickers].dot(weights)
            
        port_cum = (1 + port_returns).cumprod() * capital
        bench_cum = (1 + returns[benchmark]).cumprod() * capital
        
        return {
            "dates": returns.index.strftime('%Y-%m-%d').tolist(),
            "portfolio": port_cum.round(2).tolist(),
            "benchmark": bench_cum.round(2).tolist()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur Backtest: {str(e)}")
    
def get_asset_history(tickers: list[str], period: str):
    try:
        if not tickers:
            return {"dates": [], "assets": {}}
            
        raw_data = yf.download(tickers, period=period)
        
        if raw_data.empty:
            raise ValueError("Aucune donnée trouvée.")
            
        if 'Adj Close' in raw_data:
            data = raw_data['Adj Close']
        elif 'Close' in raw_data:
            data = raw_data['Close']
        else:
            raise ValueError("Colonnes de prix introuvables.")
            
        if isinstance(data, pd.Series):
            data = data.to_frame(name=tickers[0])
            
        data = data.ffill().dropna()
        
        normalized = (data / data.iloc[0]) * 100
        
        result = {
            "dates": normalized.index.strftime('%Y-%m-%d').tolist(),
            "assets": {}
        }
        
        for ticker in tickers:
            if ticker in normalized.columns:
                result["assets"][ticker] = normalized[ticker].round(2).tolist()
                
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur Historique: {str(e)}")