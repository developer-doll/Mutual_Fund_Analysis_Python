import numpy as np

def monte_carlo_simulation(returns, weights, initial_investment=100000, years=10, simulations=1000, seed=42):
    """Generate hypothetical monthly paths from historical mean/covariance assumptions."""
    if initial_investment <= 0 or years <= 0 or simulations <= 0:
        raise ValueError("Investment, years, and simulations must be positive.")
    funds = list(weights)
    w = np.array([weights[f] for f in funds], dtype=float)
    if not funds or np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("Weights must be non-negative and total 100%.")
    history = returns[funds].dropna()
    if len(history) < 12:
        raise ValueError("At least 12 aligned monthly observations are required.")
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(history.mean().to_numpy(), history.cov().to_numpy(),
                                   size=(years * 12, simulations))
    portfolio_draws = np.einsum("tpf,f->tp", draws, w)
    portfolio_draws = np.clip(portfolio_draws, -0.99, None)
    paths = initial_investment * np.vstack([np.ones(simulations),
                                            np.cumprod(1 + portfolio_draws, axis=0)])
    return np.arange(years * 12 + 1), paths
