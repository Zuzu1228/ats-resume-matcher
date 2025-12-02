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

#yfinance download function 
def dataPull(ticker,start,end,interval): 
    # How to pull the data 
    obj = yf.Ticker(ticker)
    data = obj.history(start=start,end=end,interval=interval)
    #Making the dataframe and formatting it 
    df = data[["Open","High","Low","Close","Volume"]].copy()
    df = df.reset_index()
    #Move index to normal columns 
    df.loc[:,"Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df.loc[:,"Volume"] = df["Volume"].astype(int)
    #price rounding 
    price_cols = ["Open","High","Low","Close","Volume"]
    df.loc[:,price_cols] = df[price_cols].round(2)
    return df



if __name__ == "__main__":
    start = "2025-10-07"
    end = "2025-11-17"
    benchmark = "SPY"
    rawdata = dataPull(benchmark,start,end,"1d")
    analyzed_df, stats = analyze(rawdata)
    total_return = analyzed_df["CumulativeReturn"].iloc[-1] - 1
    print("========================================== BENCHMARK ==========================================")
    #print(f"Here is the full month of data: \n{rawdata}")
    print(f"\nHere is the last 5 days data:\n{rawdata.tail()}")
    print(f"\nThis is a statistical summary of {benchmark}: \n {stats}")
    print(f"\nThese are the returns of {benchmark}:\n{add_returns(rawdata)}")
    print(f"\nTotal return for the month: {total_return:.4%}")
    
    print(f"\n==========================================  STOCK 1 ============================================")
    stock1 = "GOOG"
    rawdata2 = dataPull(stock1,start,end,"1d")
    analyzed_df2, stats2 = analyze(rawdata2)
    total_return2 = analyzed_df2["CumulativeReturn"].iloc[-1] - 1
    
    #print(f"Here is the full month of data: \n{rawdata2}")
    print(f"\nHere is the last 5 days data:\n{rawdata2.tail()}")
    print(f"\nThis is a statistical summary of {stock1}: \n {stats2}")
    print(f"\nThese are the returns of {stock1}:\n{add_returns(rawdata2)}")
    print(f"\nTotal return for the month: {total_return2:.4%}")