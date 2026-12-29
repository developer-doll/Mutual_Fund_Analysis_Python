import numpy as np
import pandas as pd
from .metrics import annualized_return, annualized_volatility, sharpe_ratio, sortino_ratio, max_drawdown

def validate_weights(weights):
    if not weights or any((not np.isfinite(v)) or v < 0 for v in weights.values()):
        raise ValueError("Provide non-negative weights for at least one fund.")
    if not np.isclose(sum(weights.values()), 1.0, atol=1e-6):
        raise ValueError("Portfolio weights must total 100%.")

def calculate_portfolio_returns(returns, weights):
    validate_weights(weights)
    missing = set(weights) - set(returns.columns)
    if missing:
        raise ValueError(f"Unknown funds: {sorted(missing)}")
    selected = returns[list(weights)].dropna()
    return selected.mul(pd.Series(weights), axis=1).sum(axis=1).rename("Portfolio")

def portfolio_summary(r, risk_free_rate=0.04):
    return {
        "Annualized Return": annualized_return(r),
        "Annualized Volatility": annualized_volatility(r),
        "Sharpe Ratio": sharpe_ratio(r, risk_free_rate),
        "Sortino Ratio": sortino_ratio(r, risk_free_rate),
        "Maximum Drawdown": max_drawdown(r),
    }
