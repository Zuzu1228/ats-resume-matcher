# app.py
# Streamlit front-end for your quant_tools analytics

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np 

from quant_tools.data import dataPull
from quant_tools.analytics import analyze, hourly_stats, session_stats,add_trend_signal,backtest_hold_on_signal


# ----------------- Sidebar controls -----------------

st.set_page_config(page_title="NQ / GC Quant Dashboard", layout="wide")

st.sidebar.title("Controls")

ticker = st.sidebar.selectbox(
    "Ticker",
    options=["NQ=F", "GC=F", "ES=F", "CL=F", "GOOG", "SPY"],
    index=0,
)

start_date = st.sidebar.date_input("Start date", pd.to_datetime("2025-10-01"))
end_d6atetime("2025-11-14"))

interval = st.sidebar.selectbox(
    "Interval",
    options=["15m", "30m", "1h", "1d"],
    index=0,
)

st.sidebar.write("---")
if st.sidebar.button("Reload data"):
    st.experimental_rerun()


# ----------------- Data + analytics pipeline -----------------

@st.cache_data(show_spinner=False)
def load_and_analyze(ticker: str, start: str, end: str, interval: str):
    df_raw = dataPull(ticker, start, end, interval)
    df_analyzed, stats = analyze(df_raw)
    return df_raw, df_analyzed, stats


with st.spinner("Loading data and running analytics..."):
    df_raw, df, stats = load_and_analyze(
        ticker,
        start_date.strftime("%Y-%m-%d"),
        end_date.strftime("%Y-%m-%d"),
        interval,
    )


# ----------------- Layout: top summary -----------------

st.title("Quant Dashboard:" + ticker)
st.caption("Powered by your quant_tools package")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Summary Stats")
    st.write(stats)

with col2:
    st.subheader("Session Stats (RTH vs ETH)")
    try:
        sess = session_stats(df)
        st.dataframe(sess)
    except Exception as e:
        st.write("Session stats error:", e)

with col3:
    st.subheader("Hourly Stats")
    try:
        hour = hourly_stats(df)
        st.dataframe(hour)
    except Exception as e:
        st.write("Hourly stats error:", e)


# ----------------- Tabs for charts -----------------

tab_price, tab_returns, tab_drawdown, tab_strategy = st.tabs(
    ["📈 Price & Volume", "📉 Returns", "📉 Drawdown / CumReturn", "🤖 Strategy / Backtest"]
)


# ---- Price & Volume tab ----
with tab_price:
    st.subheader("Price + Volume")

    # Make a safe copy for plotting
    df_plot = df.copy()
    df_plot["Date"] = pd.to_datetime(df_plot["Date"])
    df_plot = df_plot.sort_values("Date").reset_index(drop=True)

    # ====== TOP: Price, BOTTOM: Volume ======
    fig, (ax_price, ax_vol) = plt.subplots(
        2, 1,
        figsize=(12, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )

    # Price
    ax_price.plot(df_plot["Date"], df_plot["Close"], label="Close", color="black")
    ax_price.set_ylabel("Price")
    ax_price.grid(True)
    ax_price.legend()

    # Volume
    if "Volume" in df_plot.columns:
        ax_vol.bar(df_plot["Date"], df_plot["Volume"], color="gray", alpha=0.4)
        ax_vol.set_ylabel("Volume")
        ax_vol.grid(True)

    fig.autofmt_xdate()
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("Candles + Volume")

    # ====== Candles + Volume (two subplots) ======
    fig2, (ax_candles, ax_vol2) = plt.subplots(
        2, 1,
        figsize=(12, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )

    # Split into up and down candles using filtered DataFrames
    df_up = df_plot[df_plot["Close"] >= df_plot["Open"]]
    df_down = df_plot[df_plot["Close"] < df_plot["Open"]]

    # Wicks
    ax_candles.vlines(
        df_plot["Date"],
        df_plot["Low"],
        df_plot["High"],
        color="black",
        linewidth=0.5
    )

    # Bodies - up candles
    ax_candles.bar(
        df_up["Date"],
        df_up["Close"] - df_up["Open"],
        bottom=df_up["Open"],
        width=0.0008,
        color="green",
        edgecolor="black",
        linewidth=0.3,
        alpha=0.9,
    )

    # Bodies - down candles
    ax_candles.bar(
        df_down["Date"],
        df_down["Close"] - df_down["Open"],
        bottom=df_down["Open"],
        width=0.0008,
        color="red",
        edgecolor="black",
        linewidth=0.3,
        alpha=0.9,
    )

    # MAs + BB if present
    if "MA9" in df_plot.columns:
        ax_candles.plot(df_plot["Date"], df_plot["MA9"], label="MA9", linewidth=1)
    if "MA21" in df_plot.columns:
        ax_candles.plot(df_plot["Date"], df_plot["MA21"], label="MA21", linestyle="--", linewidth=1)
    if {"BB_Upper", "BB_Lower"}.issubset(df_plot.columns):
        ax_candles.plot(df_plot["Date"], df_plot["BB_Upper"], linewidth=0.8)
        ax_candles.plot(df_plot["Date"], df_plot["BB_Lower"], linewidth=0.8)
        ax_candles.fill_between(
            df_plot["Date"],
            df_plot["BB_Upper"],
            df_plot["BB_Lower"],
            alpha=0.08,
        )

    ax_candles.set_ylabel("Price")
    ax_candles.set_title(f"{ticker} – Candles + Volume")
    ax_candles.legend()

    # Volume under candles
    if "Volume" in df_plot.columns:
        ax_vol2.bar(df_plot["Date"], df_plot["Volume"], alpha=0.3)
        ax_vol2.set_ylabel("Volume")
        ax_vol2.grid(True)

    fig2.autofmt_xdate()
    st.pyplot(fig2)

# ---- Returns tab ----
with tab_returns:
    st.subheader("Returns Time Series")
    fig3, ax = plt.subplots(figsize=(10, 4))
    if "Return" in df.columns:
        ax.plot(df["Date"], df["Return"])
    ax.set_ylabel("Return")
    ax.grid(True)
    ax.set_title(f"{ticker} - Returns")
    fig3.autofmt_xdate()
    st.pyplot(fig3)

    st.subheader("Returns Histogram")
    fig4, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df["Return"].dropna(), bins=50)
    ax.set_title("Return Distribution")
    st.pyplot(fig4)


# ---- Drawdown / CumReturn tab ----
with tab_drawdown:
    st.subheader("Cumulative Return (growth of $1)")
    if "CumulativeReturn" in df.columns:
        fig5, ax = plt.subplots(figsize=(10, 4))
        ax.plot(df["Date"], df["CumulativeReturn"])
        ax.set_ylabel("Cumulative Return")
        ax.grid(True)
        ax.set_title(f"{ticker} - Cumulative Return")
        fig5.autofmt_xdate()
        st.pyplot(fig5)
    else:
        st.write("No CumulativeReturn column. Check analyze() logic.")

    st.subheader("Drawdown")
    if "Drawdown" in df.columns:
        fig6, ax = plt.subplots(figsize=(10, 4))
        ax.plot(df["Date"], df["Drawdown"])
        ax.set_ylabel("Drawdown")
        ax.grid(True)
        ax.set_title(f"{ticker} - Drawdown")
        fig6.autofmt_xdate()
        st.pyplot(fig6)
    else:
        st.write("No Drawdown column. Check analyze() logic.")
        
# ---- Strategy / Backtest tab ----
with tab_strategy:
    st.subheader("Trend-Following Strategy Backtest")

    st.markdown(
        """
        **Logic (simple demo):**
        - Long-only when `MA9 > MA50` (trend up)  
        - Flat otherwise  
        - Position is applied from the *next bar* to avoid lookahead  
        """
    )

    # Sidebar controls for this strategy (optional tuning later)
    col_strat1, col_strat2 = st.columns(2)
    with col_strat1:
        show_equity = st.checkbox("Show equity curve", value=True)
    with col_strat2:
        show_strat_dd = st.checkbox("Show strategy drawdown", value=True)

    # Build signal + run backtest
    df_trend = add_trend_signal(df)
    df_trend_bt, strat_stats = backtest_hold_on_signal(df_trend)

    st.subheader("Strategy Stats")
    st.write(strat_stats)

    if show_equity:
        st.subheader("Strategy Equity Curve (growth of $1)")
        fig_eq, ax = plt.subplots(figsize=(10, 4))
        ax.plot(df_trend_bt["Date"], df_trend_bt["StrategyEquity"])
        ax.set_ylabel("Equity")
        ax.grid(True)
        ax.set_title(f"{ticker} - Trend Strategy Equity Curve")
        fig_eq.autofmt_xdate()
        st.pyplot(fig_eq)

    if show_strat_dd:
        st.subheader("Strategy Drawdown")
        fig_dd, ax = plt.subplots(figsize=(10, 4))
        ax.plot(df_trend_bt["Date"], df_trend_bt["StrategyDrawdown"])
        ax.set_ylabel("Drawdown")
        ax.grid(True)
        ax.set_title(f"{ticker} - Trend Strategy Drawdown")
        fig_dd.autofmt_xdate()
        st.pyplot(fig_dd)

