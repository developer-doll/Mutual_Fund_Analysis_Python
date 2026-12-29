# Mutual Fund Analysis Using Python

An educational Python project to explore mutual fund performance, calculate risk/return metrics, build a weighted portfolio, and run hypothetical Monte Carlo simulations through a Streamlit dashboard.

> **Data disclaimer:** The included NAV dataset is synthetic sample data, not actual mutual fund market data. This project is for learning only, not investment advice. Historical or simulated results do not guarantee future performance.

## Features
- Data loading, validation, cleaning, and monthly return calculation with Pandas.
- Annualized return, annualized volatility, Sharpe ratio, Sortino ratio, maximum drawdown, and expense ratio analysis.
- Custom portfolio allocation with weights totaling 100%.
- Portfolio-level historical return and risk analysis.
- Monte Carlo simulation to illustrate a range of hypothetical outcomes.
- Interactive Streamlit dashboard with Plotly charts.

## Project structure
```text
Mutual_Fund_Analysis_Python/
├── app.py
├── requirements.txt
├── README.md
├── PROJECT_OVERVIEW.md
├── .gitignore
├── data/mutual_fund_nav.csv
├── notebooks/analysis_walkthrough.md
└── src/mutual_fund/
    ├── __init__.py
    ├── data_loader.py
    ├── metrics.py
    ├── portfolio.py
    └── simulation.py
```

## Run locally
```bash
git clone https://github.com/<your-username>/Mutual_Fund_Analysis_Python.git
cd Mutual_Fund_Analysis_Python
python -m venv .venv
```
Windows PowerShell: `.venv\Scripts\Activate.ps1`  
macOS/Linux: `source .venv/bin/activate`

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Metrics
- **Annualized return:** Geometric annual growth rate estimated from monthly returns.
- **Annualized volatility:** Standard deviation of monthly returns multiplied by √12.
- **Sharpe ratio:** Annualized excess return divided by annualized volatility.
- **Sortino ratio:** Annualized excess return divided by annualized downside deviation.
- **Maximum drawdown:** Largest peak-to-trough decline in cumulative portfolio value.

## Assumptions and limitations
Portfolio returns are calculated using fixed target weights each month (a simplified periodic-rebalancing assumption). Monte Carlo paths use a multivariate normal approximation to historical monthly returns. Taxes, transaction costs, exit loads, investor cash flows, and fund-specific restrictions are not modeled. Simulation results are not forecasts or guarantees.

## Extending the project
A future version can connect to a licensed market-data provider, add benchmark comparisons, rolling risk metrics, transaction costs, constrained optimization, automated tests, and downloadable reports. Review data-provider terms and validate the meaning and adjustment of NAV/distribution data before using real data.

## Disclaimer
This repository is an educational analytics demonstration, not financial advice or a recommendation to buy, sell, or hold any fund. Consult a qualified financial professional before making investment decisions.
