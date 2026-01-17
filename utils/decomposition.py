import pandas as pd


def rolling_decompose(series: pd.Series, trend_window: int = 5):
    s = pd.Series(series).dropna().astype(float)
    trend = s.rolling(trend_window, center=True, min_periods=1).mean()
    resid = s - trend
    return trend, resid
