import numpy as np
import pandas as pd

PER_YEAR = 12

def annualized_return(r):
    r = r.dropna()
    if len(r) == 0 or (1 + r).le(0).any():
        return np.nan
    return float(np.prod(1 + r) ** (PER_YEAR / len(r)) - 1)

def annualized_volatility(r):
    r = r.dropna()
    return float(r.std(ddof=1) * np.sqrt(PER_YEAR)) if len(r) > 1 else np.nan

def sharpe_ratio(r, risk_free_rate=0.04):
    r = r.dropna()
    vol = annualized_volatility(r)
    if len(r) == 0 or not np.isfinite(vol) or vol == 0:
        return np.nan
    return float((r.mean() * PER_YEAR - risk_free_rate) / vol)

def sortino_ratio(r, risk_free_rate=0.04):
    r = r.dropna()
    if len(r) == 0:
        return np.nan
    monthly_rf = (1 + risk_free_rate) ** (1 / PER_YEAR) - 1
    downside = np.minimum(r - monthly_rf, 0)
    downside_dev = np.sqrt(np.mean(downside ** 2)) * np.sqrt(PER_YEAR)
    return float(((r.mean() - monthly_rf) * PER_YEAR) / downside_dev) if downside_dev > 0 else np.nan

def max_drawdown(r):
    r = r.dropna()
    if len(r) == 0:
        return np.nan
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())

def summarize_returns(returns, expense_ratios, risk_free_rate=0.04):
    rows = []
    for fund in returns:
        r = returns[fund].dropna()
        rows.append({
            "Fund": fund,
            "Annualized Return": annualized_return(r),
            "Annualized Volatility": annualized_volatility(r),
            "Sharpe Ratio": sharpe_ratio(r, risk_free_rate),
            "Sortino Ratio": sortino_ratio(r, risk_free_rate),
            "Maximum Drawdown": max_drawdown(r),
            "Expense Ratio": float(expense_ratios.get(fund, np.nan)),
            "Observations": len(r),
        })
    return pd.DataFrame(rows).set_index("Fund")
