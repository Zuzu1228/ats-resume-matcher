# quant_tools/analytics.py
# Author: Joseph T Salloum
# Purpose: Core analytics for quant research / strategy building

import pandas as pd
import numpy as np


# ========= BASIC FEATURE BUILDERS =========

def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Return"] = df["Close"].pct_change()
    df["LogReturn"] = np.log1p(df["Return"])
    return df


def add_volatility(df: pd.DataFrame, window: int = 15) -> pd.DataFrame:
    df = df.copy()
    if "Return" not in df.columns:
        df = add_returns(df)
    df["RollingVol"] = df["Return"].rolling(window).std()
    return df


def add_atr(df: pd.DataFrame, period: int = 15) -> pd.DataFrame:
    df = df.copy()
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()

    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(period).mean()
    return df


def add_drawdown(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Return" not in df.columns:
        df = add_returns(df)
    df["CumulativeReturn"] = (1 + df["Return"]).cumprod()
    df["Peak"] = df["CumulativeReturn"].cummax()
    df["Drawdown"] = df["CumulativeReturn"] / df["Peak"] - 1
    return df


def add_ma_bb(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Moving averages
    df["MA9"] = df["Close"].rolling(window=9).mean()
    df["MA21"] = df["Close"].rolling(window=21).mean()

    # Bollinger Bands (20 period, 2 std)
    window = 20
    std_mult = 2

    rolling_mean = df["Close"].rolling(window=window).mean()
    rolling_std = df["Close"].rolling(window=window).std()

    df["BB_Mid"] = rolling_mean
    df["BB_Upper"] = rolling_mean + std_mult * rolling_std
    df["BB_Lower"] = rolling_mean - std_mult * rolling_std

    return df

def add_er_zscore(df_inst,df_bench,lookback = 100, prefix= "Excess"):
    #Computes the excess returns and zscores of the trading instance and benchmark with a mean reversion strat
    inst = df_inst.copy()
    bench = df_bench.copy()
    
    if "Date" not in inst.columns or "Date" not in bench.columns:
        raise KeyError("Both dataframes must have a 'Date' column")
    
    inst["Date"] = pd.to_datetime(inst["Date"])
    bench["Date"] = pd.to_datetime(bench["Date"])
    
    inst = inst.sort_values("Date")
    bench = bench.sort_values("Date")
    
    if "Return" not in inst.columns:
        inst["Return"] = inst["Close"].pct_change()
    if "Return" not in bench.columns:
        bench["Return"] = bench["Close"].pct_change()
    
        # Align on Date
    merged = pd.merge(
        inst[["Date", "Close", "Return"]],
        bench[["Date", "Close", "Return"]],
        on="Date",
        how="inner",
        suffixes=("_inst", "_bench"),
    )

    merged[f"{prefix}Ret"] = merged["Return_inst"] - merged["Return_bench"]

    # Rolling stats on excess returns
    merged[f"{prefix}Mean"] = merged[f"{prefix}Ret"].rolling(lookback).mean()
    merged[f"{prefix}Std"] = merged[f"{prefix}Ret"].rolling(lookback).std()

    merged[f"{prefix}Z"] = (
        (merged[f"{prefix}Ret"] - merged[f"{prefix}Mean"]) /
        merged[f"{prefix}Std"]
    )
    return merged
# ========= TIME / SESSION FEATURES =========

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds:
    - Hour: 0-23
    - Minute: 0-59
    - IntradayMinute: minutes since midnight
    - Session: 'RTH' (9:30-16:00) vs 'ETH' (else)
    """
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    df["Hour"] = df["Date"].dt.hour
    df["Minute"] = df["Date"].dt.minute
    df["IntradayMinute"] = df["Hour"] * 60 + df["Minute"]

    # crude RTH definition for futures (you can refine later)
    rth_mask = (df["Hour"] > 9) & (df["Hour"] < 16)  # 10:00-15:59
    # treat 9:30-10:00 as RTH as well
    rth_mask |= ((df["Hour"] == 9) & (df["Minute"] >= 30))

    df["Session"] = np.where(rth_mask, "RTH", "ETH")
    return df


def add_forward_returns(df: pd.DataFrame, horizons=(1, 4, 16)) -> pd.DataFrame:
    """
    Adds forward returns over different horizons (number of bars).
    Example:
    - horizons=(1, 4, 16) → FwdRet_1, FwdRet_4, FwdRet_16
    """
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    for h in horizons:
        col = f"FwdRet_{h}"
        df[col] = df["Close"].shift(-h) / df["Close"] - 1

    return df


def add_vol_regime(df: pd.DataFrame, window: int = 50) -> pd.DataFrame:
    """
    Labels each bar as Low/Med/High vol based on RollingVol quantiles.
    Useful to see if your edge only works in certain vol regimes.
    """
    df = df.copy()
    if "RollingVol" not in df.columns:
        df = add_volatility(df)

    vol = df["RollingVol"]
    low_thr = vol.rolling(window).quantile(0.33)
    high_thr = vol.rolling(window).quantile(0.66)

    regime = np.where(vol <= low_thr, "Low",np.where(vol >= high_thr, "High", "Med"))

    df["VolRegime"] = regime
    return df


# ========= STATS / EDGE EXPLORATION =========

def compute_autocorr(df: pd.DataFrame, lags=(1, 5, 10)) -> dict:
    """
    Returns autocorrelation of 'Return' for given lags.
    """
    if "Return" not in df.columns:
        df = add_returns(df)

    out = {}
    for lag in lags:
        out[f"Autocorr_{lag}"] = df["Return"].autocorr(lag=lag)
    return out


def hourly_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mean/vol of returns by hour of day.
    """
    if "Return" not in df.columns:
        df = add_returns(df)
    if "Hour" not in df.columns:
        df = add_time_features(df)

    grp = df.groupby("Hour")["Return"]
    stats = grp.agg(
        Count="count",
        MeanReturn="mean",
        Volatility="std"
    )
    stats["Sharpe_approx"] = stats["MeanReturn"] / stats["Volatility"]
    return stats


def session_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mean/vol of returns by Session (RTH vs ETH).
    """
    if "Return" not in df.columns:
        df = add_returns(df)
    if "Session" not in df.columns:
        df = add_time_features(df)

    grp = df.groupby("Session")["Return"]
    stats = grp.agg(
        Count="count",
        MeanReturn="mean",
        Volatility="std"
    )
    stats["Sharpe_approx"] = stats["MeanReturn"] / stats["Volatility"]
    return stats


# ========= SUMMARY / MASTER PIPELINE =========

def summary_stats(df: pd.DataFrame) -> pd.Series:
    if "Return" not in df.columns:
        df = add_returns(df)
    if "Drawdown" not in df.columns or "CumulativeReturn" not in df.columns:
        df = add_drawdown(df)

    mean_ret = df["Return"].mean()
    vol = df["Return"].std()

    sharpe = np.nan
    if vol != 0 and not np.isnan(vol):
        sharpe = mean_ret / vol

    stats = {
        "Mean Return": mean_ret,
        "Volatility": vol,
        "Sharpe (approx)": sharpe,
        "Max Drawdown": df["Drawdown"].min(),
        "Total Return": df["CumulativeReturn"].iloc[-1] - 1,
    }

    # add simple autocorrs
    ac = compute_autocorr(df, lags=(1, 5))
    stats.update(ac)

    return pd.Series(stats)


def analyze(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Main pipeline:
    - returns, vol, ATR, drawdown, MA/BB
    - time features
    - forward returns
    - vol regime
    - summary stats
    """
    out = df.copy()
    out = add_returns(out)
    out = add_volatility(out)
    out = add_atr(out)
    out = add_drawdown(out)
    out = add_ma_bb(out)
    out = add_time_features(out)
    out = add_forward_returns(out)
    out = add_vol_regime(out)

    stats = summary_stats(out)
    return out, stats

def add_trend_signal(df):
    df = df.copy()
    if"MA9" not in df.columns:
        df["MA9"] = df["Close"].rolling(9).mean()
    if"MA21" not in df.columns:
        df["MA21"] = df["Close"].rolling(21).mean()
    
    df["TrendSignal"] = (df["MA9"] > df["MA21"]).astype(int)
    return df 

def backtest_hold_on_signal(df, signal_col="TrendSignal"):
    """
    Very simple backtest:
    - Position = 1 when signal is on, 0 otherwise (shifted by 1 bar so you enter AFTER the signal)
    - StrategyReturn = Position * Return
    - Equity = cumulative product of (1 + StrategyReturn)

    Returns (df_with_strategy_cols, stats_series)
    """
    df = df.copy()

    # Ensure returns exist
    if "Return" not in df.columns:
        from quant_tools.analytics import add_returns  # or just call your local add_returns
        df = add_returns(df)

    if signal_col not in df.columns:
        raise ValueError(f"Signal column '{signal_col}' not found in DataFrame.")

    # Position: use previous bar's signal to avoid lookahead
    df["Position"] = df[signal_col].shift(1).fillna(0)

    # Strategy returns
    df["StrategyReturn"] = df["Position"] * df["Return"]
    df["StrategyEquity"] = (1 + df["StrategyReturn"]).cumprod()

    # Strategy drawdown
    df["StrategyPeak"] = df["StrategyEquity"].cummax()
    df["StrategyDrawdown"] = df["StrategyEquity"] / df["StrategyPeak"] - 1

    # Basic stats
    mean_ret = df["StrategyReturn"].mean()
    vol = df["StrategyReturn"].std()

    sharpe = np.nan
    if vol and not np.isnan(vol):
        sharpe = mean_ret / vol

    stats = {
        "Strat Mean Return": mean_ret,
        "Strat Volatility": vol,
        "Strat Sharpe (approx)": sharpe,
        "Strat Total Return": df["StrategyEquity"].iloc[-1] - 1,
        "Strat Max Drawdown": df["StrategyDrawdown"].min(),
        "Avg Position": df["Position"].mean(),
    }

    return df, pd.Series(stats)