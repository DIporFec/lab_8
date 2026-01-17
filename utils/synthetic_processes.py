import numpy as np
import pandas as pd


def synth_trend_season(n=240, trend=0.03, season_amp=3.0, period=30, noise_std=0.8, seed=42) -> pd.Series:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = trend * t + season_amp * np.sin(2 * np.pi * t / period) + rng.normal(0, noise_std, n)
    return pd.Series(x, index=np.arange(n), name="Trend+Season")


def synth_ar1(n=240, phi=0.85, noise_std=1.0, seed=42) -> pd.Series:
    rng = np.random.default_rng(seed)
    x = np.zeros(n, dtype=float)
    e = rng.normal(0, noise_std, n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return pd.Series(x, index=np.arange(n), name="AR(1)")


def synth_random_walk_anomalies(
        n=240,
        drift=0.02,
        noise_std=0.7,
        anom_frac=0.03,
        anom_scale=8.0,
        seed=42
) -> pd.Series:
    rng = np.random.default_rng(seed)
    e = rng.normal(0, noise_std, n)
    x = np.cumsum(drift + e)

    k = max(1, int(n * anom_frac))
    idx = rng.choice(np.arange(n), size=k, replace=False)
    x[idx] += rng.normal(0, anom_scale, size=k)

    return pd.Series(x, index=np.arange(n), name="RandomWalk+Anomalies")


def build_custom_processes(n=240, seed=42) -> dict:
    return {
        "Trend+Season": synth_trend_season(n=n, seed=seed),
        "AR(1)": synth_ar1(n=n, seed=seed + 1),
        "RandomWalk+Anomalies": synth_random_walk_anomalies(n=n, seed=seed + 2),
    }
