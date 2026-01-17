import pandas as pd
import numpy as np


def correlation_analysis(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    num = df.select_dtypes(include=[np.number]).copy()
    if num.shape[1] == 0:
        raise ValueError("No numeric columns found for correlation analysis.")
    return num.corr(method=method)
