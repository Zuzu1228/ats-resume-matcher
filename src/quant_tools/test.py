from quant_tools.plotting import plot_price, plot_returns
from quant_tools.data import dataPull
from quant_tools.analytics import analyze

ticker="GOOG"
start="2025-10-01"
end="2025-11-14"

df = dataPull(ticker, start, end, "1d")
analyzed, stats = analyze(df)

print(stats)

plot_price(analyzed, "GOOG")
plot_returns(analyzed, "GOOG")
