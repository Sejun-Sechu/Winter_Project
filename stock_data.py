import yfinance as yf
import json
from pathlib import Path

def load_stock_data(ticker="AAPL", save_json=True):
    stock = yf.Ticker(ticker)
    stock_history = stock.history(
        period="max",
        interval="1d",
        auto_adjust=False,
        actions=False,
    )

    stock_history = stock_history.sort_index()
    close = stock_history["Close"].dropna()
    volume = stock_history.loc[close.index, "Volume"]

    stock_history["Return1D"] = close / close.shift(1) - 1
    stock_history["Return5D"] = close / close.shift(5) - 1
    average_volume = volume.shift(1).rolling(20).mean()
    stock_history["RelativeVolume"] = volume / average_volume.where(average_volume > 0) - 1
    stock_history["MA5_ratio"] = stock_history["Close"] / stock_history["Close"].rolling(5).mean() - 1
    stock_history["MA20_ratio"] = stock_history["Close"] / stock_history["Close"].rolling(20).mean() - 1
    stock_history["Volatility_5d"] = stock_history["Return1D"].rolling(5).std()
    stock_history["Volatility_20d"] = stock_history["Return1D"].rolling(20).std()

    if not save_json:
        return stock_history

    record = []
    for date, price in close.items():
        record.append({
            "date": date.strftime("%Y-%m-%d"),
            "close": float(price),
        })

    output_path = Path(__file__).parent / "web" / "prices.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(record, file, indent=2)

    return stock_history

