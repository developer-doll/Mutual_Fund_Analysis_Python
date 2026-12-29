import pandas as pd

REQUIRED = {"date", "fund", "nav", "expense_ratio"}

def load_nav_data(path):
    """Load, validate, and clean long-format NAV observations."""
    df = pd.read_csv(path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
    df["expense_ratio"] = pd.to_numeric(df["expense_ratio"], errors="coerce")
    df = df.dropna(subset=["date", "fund", "nav", "expense_ratio"])
    df = df[df["nav"] > 0].sort_values(["fund", "date"])
    return df.drop_duplicates(["fund", "date"], keep="last")

def make_return_matrix(df):
    nav = df.pivot(index="date", columns="fund", values="nav").sort_index()
    return nav.pct_change(fill_method=None).dropna(how="all")
