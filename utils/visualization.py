import matplotlib.pyplot as plt
import pandas as pd
from .decomposition import rolling_decompose


def plot_series(series: pd.Series, title: str, xlabel="t", ylabel="value"):
    s = pd.Series(series).dropna()
    plt.figure(figsize=(12, 4))
    plt.plot(s.index, s.values)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid()
    plt.show()


def plot_rolling_decomposition(series: pd.Series, title: str, trend_window: int = 5):
    s = pd.Series(series).dropna()
    trend, resid = rolling_decompose(s, trend_window=trend_window)

    plt.figure(figsize=(12, 7))
    plt.subplot(3, 1, 1)
    plt.plot(s.index, s.values)
    plt.title(f"{title}: Original")
    plt.grid()

    plt.subplot(3, 1, 2)
    plt.plot(trend.index, trend.values)
    plt.title(f"{title}: Trend (rolling mean, window={trend_window})")
    plt.grid()

    plt.subplot(3, 1, 3)
    plt.plot(resid.index, resid.values)
    plt.title(f"{title}: Residuals")
    plt.grid()

    plt.tight_layout()
    plt.show()
