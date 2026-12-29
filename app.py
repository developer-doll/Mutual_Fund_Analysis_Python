from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from mutual_fund.data_loader import load_nav_data, make_return_matrix
from mutual_fund.metrics import summarize_returns
from mutual_fund.portfolio import calculate_portfolio_returns, portfolio_summary
from mutual_fund.simulation import monte_carlo_simulation

st.set_page_config(page_title="Mutual Fund Analysis", page_icon="📈", layout="wide")
st.title("Mutual Fund Analysis Using Python")
st.caption("Educational portfolio analytics using synthetic demonstration data.")
st.warning("Synthetic sample NAV data only. This is not investment advice.")

@st.cache_data
def load_all():
    data = load_nav_data(ROOT / "data" / "mutual_fund_nav.csv")
    returns = make_return_matrix(data)
    expenses = data.groupby("fund")["expense_ratio"].last()
    return data, returns, expenses

try:
    data, returns, expenses = load_all()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

rf = st.sidebar.number_input("Annual risk-free rate (%)", 0.0, 20.0, 4.0, 0.25) / 100
st.subheader("Fund performance comparison")
metrics = summarize_returns(returns, expenses, rf)
st.dataframe(metrics.style.format({
    "Annualized Return": "{:.2%}", "Annualized Volatility": "{:.2%}",
    "Sharpe Ratio": "{:.2f}", "Sortino Ratio": "{:.2f}",
    "Maximum Drawdown": "{:.2%}", "Expense Ratio": "{:.2%}"
}), use_container_width=True)

nav = data.pivot(index="date", columns="fund", values="nav")
indexed = nav.div(nav.iloc[0]).mul(100)
st.plotly_chart(px.line(indexed, title="Growth of 100 hypothetical NAV units"),
                use_container_width=True)

st.subheader("Build a sample portfolio")
funds = list(returns.columns)
selected = st.multiselect("Select funds", funds, default=funds[:2])
if not selected:
    st.info("Select at least one fund.")
    st.stop()

weights = {}
cols = st.columns(min(3, len(selected)))
for i, fund in enumerate(selected):
    default = 60.0 if i == 0 and len(selected) == 2 else (40.0 if i == 1 and len(selected) == 2 else (100.0 if len(selected) == 1 else 0.0))
    with cols[i % len(cols)]:
        weights[fund] = st.number_input(f"{fund} allocation (%)", 0.0, 100.0,
                                        default, 5.0, key=f"w_{fund}") / 100

st.metric("Total allocation", f"{sum(weights.values()):.1%}")
if not np.isclose(sum(weights.values()), 1.0, atol=1e-6):
    st.error("Allocations must total exactly 100%.")
    st.stop()

pr = calculate_portfolio_returns(returns, weights)
ps = portfolio_summary(pr, rf)
a, b, c = st.columns(3)
a.metric("Annualized return", f"{ps['Annualized Return']:.2%}")
b.metric("Annualized volatility", f"{ps['Annualized Volatility']:.2%}")
c.metric("Sharpe ratio", f"{ps['Sharpe Ratio']:.2f}" if pd.notna(ps["Sharpe Ratio"]) else "N/A")
d, e = st.columns(2)
d.metric("Sortino ratio", f"{ps['Sortino Ratio']:.2f}" if pd.notna(ps["Sortino Ratio"]) else "N/A")
e.metric("Maximum drawdown", f"{ps['Maximum Drawdown']:.2%}")
growth = (1 + pr).cumprod()
st.plotly_chart(px.line(x=growth.index, y=growth.values,
                        title="Historical growth of one unit in the sample portfolio"),
                use_container_width=True)
st.plotly_chart(px.pie(names=list(weights), values=list(weights.values()),
                       title="Portfolio allocation"), use_container_width=True)

st.subheader("Hypothetical Monte Carlo simulation")
initial = st.number_input("Initial investment amount (₹)", min_value=1000.0,
                          value=100000.0, step=5000.0)
years = st.slider("Investment horizon (years)", 1, 30, 10)
runs = st.select_slider("Simulation paths", options=[250, 500, 1000, 2000], value=1000)
if st.button("Run simulation"):
    try:
        months, paths = monte_carlo_simulation(returns, weights, initial, years, runs)
        band = pd.DataFrame({
            "Month": months,
            "10th percentile": np.percentile(paths, 10, axis=1),
            "Median": np.percentile(paths, 50, axis=1),
            "90th percentile": np.percentile(paths, 90, axis=1)
        })
        st.plotly_chart(px.line(band, x="Month",
                                y=["10th percentile", "Median", "90th percentile"],
                                title="Illustrative range of simulated portfolio values"),
                        use_container_width=True)
        ending = paths[-1]
        st.write({
            "10th percentile": f"₹{np.percentile(ending, 10):,.0f}",
            "Median": f"₹{np.percentile(ending, 50):,.0f}",
            "90th percentile": f"₹{np.percentile(ending, 90):,.0f}"
        })
        st.caption("Model-based hypothetical outcomes, not predictions or guarantees.")
    except Exception as exc:
        st.error(str(exc))

with st.expander("Methodology and limitations"):
    st.markdown("Monthly NAV percentage changes are used as returns. Portfolio weights are held at target levels each month. Monte Carlo paths use a multivariate normal approximation to historical sample returns. Taxes, fees beyond the illustrative expense ratio, exit loads, transaction costs, and cash flows are not modeled.")
with st.expander("Preview data"):
    st.dataframe(data.head(20), use_container_width=True)
