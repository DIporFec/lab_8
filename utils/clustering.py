import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from scipy.stats import skew, kurtosis
from statsmodels.tsa.stattools import acf, adfuller


def _safe_adf_pvalue(x: np.ndarray) -> float:
    x = pd.Series(x).dropna().astype(float).values
    if len(x) < 10:
        return np.nan
    try:
        _, p, *_ = adfuller(x)
        return float(p)
    except Exception:
        return np.nan


def _acf_at_lag(x: np.ndarray, lag: int) -> float:
    x = pd.Series(x).dropna().astype(float).values
    if len(x) <= lag:
        return np.nan
    try:
        a = acf(x, nlags=max(lag, 1), fft=False)
        return float(a[lag]) if len(a) > lag else np.nan
    except Exception:
        return np.nan


def _trend_strength_rolling(x: np.ndarray, window: int = 5) -> float:
    s = pd.Series(x).dropna().astype(float)
    if len(s) < 5:
        return np.nan
    trend = s.rolling(window, center=True, min_periods=1).mean()
    resid = s - trend
    vx = float(np.var(s.values))
    vr = float(np.var(resid.values))
    if vx <= 1e-12:
        return 0.0
    val = 1.0 - (vr / vx)
    return float(np.clip(val, 0.0, 1.0))


def build_feature_matrix(series_dict: dict, trend_window: int = 5) -> pd.DataFrame:
    features = {}

    for name, s in series_dict.items():
        x = pd.Series(s).dropna().astype(float).values

        features[name] = {
            "n": len(x),
            "mean": float(np.mean(x)) if len(x) else np.nan,
            "std": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
            "skewness": float(skew(x)) if len(x) > 2 else np.nan,
            "kurtosis": float(kurtosis(x)) if len(x) > 3 else np.nan,
            "acf_lag1": _acf_at_lag(x, 1),
            "acf_lag3": _acf_at_lag(x, 3),
            "acf_lag7": _acf_at_lag(x, 7),
            "adf_p_value": _safe_adf_pvalue(x),
            "trend_strength": _trend_strength_rolling(x, window=trend_window),
        }

    df = pd.DataFrame(features)
    return df


def cluster_time_series(series_dict: dict, n_clusters: int = 3, trend_window: int = 5, random_state: int = 42):
    feature_df = build_feature_matrix(series_dict, trend_window=trend_window)

    X = feature_df.T.copy()

    if "n" in X.columns:
        X = X.drop(columns=["n"])

    X = X.fillna(X.mean(numeric_only=True)).fillna(0.0)

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    labels = model.fit_predict(X.values)

    label_series = pd.Series(labels, index=X.index, name="cluster")
    return label_series, feature_df, model
