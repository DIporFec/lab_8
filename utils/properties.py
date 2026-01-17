import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from statsmodels.tsa.stattools import adfuller, acf


def time_series_properties(series: pd.Series, max_acf_lag: int = 10) -> dict:
    s = pd.Series(series).dropna().astype(float)
    out = {}

    out["n"] = int(len(s))
    out["mean"] = float(s.mean())
    out["variance"] = float(s.var())
    out["std"] = float(s.std())
    out["min"] = float(s.min())
    out["max"] = float(s.max())
    out["skewness"] = float(skew(s)) if len(s) > 2 else np.nan
    out["kurtosis"] = float(kurtosis(s)) if len(s) > 3 else np.nan

    if len(s) >= 10:
        adf_stat, p_value, *_ = adfuller(s)
        out["adf_statistic"] = float(adf_stat)
        out["adf_p_value"] = float(p_value)
        out["stationary"] = bool(p_value < 0.05)
    else:
        out["adf_statistic"] = np.nan
        out["adf_p_value"] = np.nan
        out["stationary"] = np.nan

    nlags = min(max_acf_lag, len(s) - 1) if len(s) > 1 else 0
    if nlags >= 1:
        acf_vals = acf(s, nlags=nlags, fft=False)
        # provide a few common lags if present
        out["acf_lag1"] = float(acf_vals[1]) if len(acf_vals) > 1 else np.nan
        out["acf_lag3"] = float(acf_vals[3]) if len(acf_vals) > 3 else np.nan
        out["acf_lag7"] = float(acf_vals[7]) if len(acf_vals) > 7 else np.nan
    else:
        out["acf_lag1"] = np.nan
        out["acf_lag3"] = np.nan
        out["acf_lag7"] = np.nan

    return out


def properties_table(series_dict: dict, round_digits: int = 4) -> pd.DataFrame:
    props = {}

    for name, s in series_dict.items():
        props[name] = time_series_properties(s)

    df = pd.DataFrame(props)
    return df.round(round_digits)

