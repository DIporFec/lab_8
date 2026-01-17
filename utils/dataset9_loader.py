import numpy as np
import pandas as pd


def load_dataset9(xlsx_path: str) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path)
    if "Quantity" in df.columns and "Price" in df.columns:
        df["Total"] = df["Quantity"] * df["Price"]
    else:
        raise ValueError("Expected columns 'Quantity' and 'Price' in Data_Set_9.xlsx")

    df["t"] = np.arange(len(df), dtype=int)
    return df


def build_time_series(df: pd.DataFrame) -> dict:
    t = df["t"].values

    series = {
        "Total": pd.Series(df["Total"].values, index=t, name="Total"),
        "Price": pd.Series(df["Price"].values, index=t, name="Price"),
        "Quantity": pd.Series(df["Quantity"].values, index=t, name="Quantity"),
        "CumTotal": pd.Series(df["Total"].cumsum().values, index=t, name="CumTotal"),
    }
    return series
