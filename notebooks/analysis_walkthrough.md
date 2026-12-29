# Analysis Walkthrough

```python
import sys
sys.path.insert(0, "src")
from mutual_fund.data_loader import load_nav_data, make_return_matrix
from mutual_fund.metrics import summarize_returns
from mutual_fund.portfolio import calculate_portfolio_returns, portfolio_summary
from mutual_fund.simulation import monte_carlo_simulation

data = load_nav_data("data/mutual_fund_nav.csv")
returns = make_return_matrix(data)
expenses = data.groupby("fund")["expense_ratio"].last()
print(summarize_returns(returns, expenses))

weights = {"Sample Equity Fund": 0.60, "Sample Bond Fund": 0.40}
portfolio = calculate_portfolio_returns(returns, weights)
print(portfolio_summary(portfolio))

months, paths = monte_carlo_simulation(returns, weights, 100000, 10, 1000)
print("Median simulated ending value:", paths[-1].mean())
```

Interpretation: compare returns together with volatility and drawdown. A higher historical return does not automatically mean a fund is suitable. Simulation output depends on assumptions and is not a prediction. The included dataset is synthetic.
