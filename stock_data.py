import yfinance as yf
import json
from pathlib import Path

stock = yf.Ticker("AAPL")

stock = yf.Ticker("AAPL")
prices = stock.history(
    period="max",
    interval="1d",
    auto_adjust=False,
    actions=False,
)

close = prices["Close"]

record = []

for date, price in close.dropna().items():
    record.append({
        "date": date.strftime("%Y-%m-%d"),
        "close": float(price),
    })

output_path = Path(__file__).parent / "web" / "prices.json"

with output_path.open("w", encoding="utf-8") as file:
    json.dump(record, file, indent=2)