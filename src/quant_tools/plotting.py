# quant_tools/plotting.py
# Author: Joseph T Salloum
# Plotting utilities for quant research

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def _ensure_date_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make sure df has a 'Date' column of dtype datetime64.
    Works whether input used a datetime index or a 'Datetime' column.
    """
    data = df.copy()

    # If 'Date' column exists, just ensure datetime and sort
    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"])
    else:
        # If index is datetime, convert it
        if isinstance(data.index, pd.DatetimeIndex):
            data = data.reset_index().rename(columns={"index": "Date"})
            data["Date"] = pd.to_datetime(data["Date"])
        # If there's a 'Datetime' column (yfinance intraday often does this)
        elif "Datetime" in data.columns:
            data = data.rename(columns={"Datetime": "Date"})
            data["Date"] = pd.to_datetime(data["Date"])
        else:
            raise KeyError("No 'Date' column or datetime index found in DataFrame.")

    data = data.sort_values("Date").reset_index(drop=True)
    return data


def plot_price(df: pd.DataFrame, ticker: str):
    data = _ensure_date_column(df)

    plt.figure(figsize=(10, 4))
    plt.plot(data["Date"], data["Close"])
    plt.title(f"{ticker} - Close Price")
    plt.ylabel("Price")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_price_volume(df: pd.DataFrame, ticker: str):
    data = _ensure_date_column(df)

    fig, ax1 = plt.subplots(figsize=(10, 4))

    # Price
    ax1.plot(data["Date"], data["Close"], label="Close")
    ax1.set_ylabel("Price")
    ax1.grid(True)

    # Volume
    ax2 = ax1.twinx()
    ax2.bar(data["Date"], data["Volume"], alpha=0.3)
    ax2.set_ylabel("Volume")

    plt.title(f"{ticker} - Price + Volume")
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()


def plot_returns(df: pd.DataFrame, ticker: str):
    data = _ensure_date_column(df)

    if "Return" not in data.columns:
        raise ValueError("DataFrame must contain a 'Return' column. Run analyze() first.")

    plt.figure(figsize=(10, 4))   
    plt.axhline(0,linestyle="--")
    plt.axhline(2,linestyle="--")
    plt.axhline(-2,linestyle="--")
    plt.plot(data["Date"], data["Return"]*1000)
    plt.title(f"{ticker} - Returns")
    plt.ylabel("Return")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
def plot_er(df, z_col="ExcessZ", title="Excess Return Z-Score", upper=2, lower=-2):
    """
    Plot excess-return Z-score with ± bands.
    
    df      = dataframe returned by add_excess_return_zscore()
    z_col   = column name for the z-score (default: 'ExcessZ')
    upper   = upper threshold line (e.g. +2)
    lower   = lower threshold line (e.g. -2)
    """

    # Ensure Date column exists
    if "Date" not in df.columns:
        df = df.copy()
        df["Date"] = df.index

    plt.figure(figsize=(14,5))

    # Main Z-score line
    plt.plot(df["Date"], df[z_col], label=z_col)

    # Zero line
    plt.axhline(0, linestyle="--", color="black", linewidth=1)

    # Threshold bands
    plt.axhline(upper, linestyle="--", color="blue", linewidth=1)
    plt.axhline(lower, linestyle="--", color="blue", linewidth=1)

    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Z-Score")
    plt.tight_layout()
    plt.show()


def plot_cumulative(df: pd.DataFrame, ticker: str):
    data = _ensure_date_column(df)

    if "CumulativeReturn" not in data.columns:
        raise ValueError("DataFrame must contain 'CumulativeReturn'. Run analyze() first.")

    plt.figure(figsize=(10, 4))
    plt.plot(data["Date"], data["CumulativeReturn"])
    plt.title(f"{ticker} - Cumulative Return (Growth of $1)")
    plt.ylabel("Cumulative Return")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_candles(df: pd.DataFrame, ticker: str):
    """
    Simple candlestick plot that works for daily or intraday data.
    Uses datetime on x-axis directly; width auto-scales based on bar spacing.
    """
    data = _ensure_date_column(df)

    # We need these columns
    required_cols = {"Open", "High", "Low", "Close"}
    missing = required_cols - set(data.columns)
    if missing:
        raise KeyError(f"Missing required columns for candles: {missing}")

    data = data.sort_values("Date").reset_index(drop=True)

    # Compute approximate bar width in days for datetime x-axis
    if len(data) >= 2:
        delta_seconds = (data["Date"].iloc[1] - data["Date"].iloc[0]).total_seconds()
        bar_width = (delta_seconds / 86400.0) * 0.8  # 0.8 of gap in days
    else:
        bar_width = 1.0 / 96  # default ~15 minutes

    # Indicators: MAs + simple Bollinger Bands
    data["MA9"] = data["Close"].rolling(9, min_periods=1).mean()
    data["MA21"] = data["Close"].rolling(21, min_periods=1).mean()
    rolling_std = data["Close"].rolling(20, min_periods=1).std()
    data["BB_Upper"] = data["MA21"] + 2 * rolling_std
    data["BB_Lower"] = data["MA21"] - 2 * rolling_std

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    # ===== Candles (ax1) =====
    up = data["Close"] >= data["Open"]
    down = ~up

    # Wick lines
    ax1.vlines(data["Date"], data["Low"], data["High"], color="black", linewidth=0.5)

    # Candle bodies
    # Up candles (green)
    ax1.bar(
        data["Date"][up],
        (data["Close"] - data["Open"])[up],
        bottom=data["Open"][up],
        width=bar_width,
        color="black",
        edgecolor="blue",
        linewidth=0.3,
        alpha=0.9,
    )

    # Down candles (red)
    ax1.bar(
        data["Date"][down],
        (data["Close"] - data["Open"])[down],
        bottom=data["Open"][down],
        width=bar_width,
        color="yellow",
        edgecolor="black",
        linewidth=0.3,
        alpha=0.9,
    )

    # MAs
    ax1.plot(data["Date"], data["MA9"], label="MA9", linewidth=2)
    ax1.plot(data["Date"], data["MA21"], label="MA21 (BB Mid)",linewidth=2)

    # Bollinger Bands
    ax1.plot(data["Date"], data["BB_Upper"], linewidth=0.8)
    ax1.plot(data["Date"], data["BB_Lower"], linewidth=0.8)
    ax1.fill_between(
        data["Date"],
        data["BB_Upper"],
        data["BB_Lower"],
        alpha=0.08,
    )

    ax1.set_title(f"{ticker}& Indicators")
    ax1.set_ylabel("Price")
    ax1.legend()

    # ===== Volume (ax2) =====
    if "Volume" in data.columns:
        ax2.bar(data["Date"], data["Volume"], width=bar_width, alpha=0.3)
        ax2.set_ylabel("Volume")
    else:
        ax2.text(0.5, 0.5, "No Volume Data", ha="center", va="center", transform=ax2.transAxes)

    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()
