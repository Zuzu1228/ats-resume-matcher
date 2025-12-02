from quant_tools.plotting import plot_price, plot_returns, plot_candles,plot_er,plot_price_volume,plot_cumulative
from quant_tools.data import dataPull, dataPull_recent
from quant_tools.analytics import summary_stats,analyze, hourly_stats, session_stats, add_er_zscore
import streamlit as st 
import pandas as pd 
import matplotlib.pyplot as plt 
import time 



inst = "GC=F"
bench ="NQ=F"
start = "2025-11-28"
end = "2025-12-2"

#Historical Data 
raw_inst = dataPull(inst,start,end,"5m")
raw_bench = dataPull(bench,start,end,"5m")

# Run through pipeline 
df_inst, stats_inst = analyze(raw_inst)
df_bench, stats_bench = analyze(raw_bench)

print(f"{inst} Stats:\n")
print(f"{stats_inst}\n")

print(f"{bench} Stats:\n")
print(f"{stats_bench}\n")

# Excess Returns + Z-score 
excess = add_er_zscore(df_inst,df_bench,lookback=100)

print("\nLatest excess z-score row:")
print(excess.iloc[-1][["Date","Close_inst","Close_bench","ExcessRet","ExcessZ"]])

last = excess.iloc[-1]
z= last["ExcessZ"]

if z< -2:
    print(f"Signal: LONG {inst} / SHORT {bench} ")
elif z > 2: 
    print(f"Signal: LONG {inst} / SHORT {bench} ")
else:
    print("Signal: FLAT --> DON'T TRADE")


plot_er(excess,z_col="ExcessZ",title=f"{inst} vs {bench} Excess Return Z-Score")
plot_candles(df_inst,inst)
plot_returns(df_inst,inst)
#plot_candles(df_bench,bench)
#plot_returns(df_bench,bench)