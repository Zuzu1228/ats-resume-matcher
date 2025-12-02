#File Name:yahoofintest.py
#Author: Joseph T Salloum  
#Purpose: This is to build test functions for later backtesting and trading needs 
#Date: 11/17/2025 

#Imports 
import yfinance as yf # to get data 
import pandas as pd # for stats 
import numpy as np 
import matplotlib.pyplot as plt # visuals 
import math
from datetime import datetime, timedelta

def dataPull(ticker, start, end, interval):
    obj = yf.Ticker(ticker)
    data = obj.history(start=start, end=end, interval=interval)

    data = data.reset_index()  # ENSURE DATE COLUMN EXISTS

    # Standardize column name
    if "Date" not in data.columns and "Datetime" in data.columns:
        data = data.rename(columns={"Datetime": "Date"})

    df = data[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()

    df["Date"] = pd.to_datetime(df["Date"])
    df["Volume"] = df["Volume"].astype(int)
    
    df = df.sort_values("Date").reset_index(drop=True)

    return df

def dataPull_recent(ticker,days,interval):
    
    end = datetime.utcnow()
    start = end - timedelta(days=days)
    
    return dataPull(ticker,start.strtime("%Y-%m-%d")),end.strtime("%Y-%m-%d",interval)
