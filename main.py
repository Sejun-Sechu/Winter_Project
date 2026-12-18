import json
from modelling.model import predict_from_data
from pathlib import Path

from stock_data import load_stock_data


if __name__ == "__main__":

    ticker = "AAPL"
    prices = load_stock_data(ticker)
    spy_data = load_stock_data("SPY", save_json=False)

    spy_close = spy_data["Close"]
    spy_return = (spy_close / spy_close.shift(1) - 1).rename("SPYReturn1D")
    prices = prices.join(spy_return, how="left")

    all_features = ["Close", "Volume", "Return1D", "Return5D", "MA5_ratio", "MA20_ratio", "Volatility_5d", "Volatility_20d", "RelativeVolume", "SPYReturn1D"]
    #features = all_features.copy()                 
    features = ["Return1D", "Return5D", "MA5_ratio", "MA20_ratio", "Volatility_5d", "Volatility_20d", "RelativeVolume", "SPYReturn1D"]
    data = prices[all_features].dropna(subset=["Close"]).reset_index().sort_values("Date")
    next_close = data["Close"].shift(-1)
    data["y"] = (next_close > data["Close"]).astype(int).where(next_close.notna())

    data = data.dropna(subset=all_features)
    data = data[["Date", *features, "y"]]

    prediction_days = 39
    record = []
    for i in range(prediction_days - 1, -1, -1):
        daily_data = data.iloc[:len(data) - i]
        p = predict_from_data(daily_data)[-1]
        date = daily_data["Date"].iloc[-1]
        record.append({
            "date": date.strftime("%Y-%m-%d"),
            "pred": p,
        })

    output_path = Path(__file__).parent / "web" / "predictions.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
