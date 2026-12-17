import json
from modeling.model import predict_from_data
from pathlib import Path

from stock_data import load_stock_data


if __name__ == "__main__":
    ticker = "AAPL"
    prices = load_stock_data(ticker)

    data = prices[["Close"]].dropna().reset_index().sort_values("Date")
    next_close = data["Close"].shift(-1)
    has_next_close = next_close.notna()
    direction = (next_close > data["Close"]).astype(int)
    data["y"] = direction.where(has_next_close)

    test_data_num = 10
    pred = predict_from_data(data, test_data_num)

    record = []
    test_dates = data["Date"].tail(len(pred))
    for date, p in zip(test_dates, pred):
        record.append({
            "date": date.strftime("%Y-%m-%d"),
            "pred": p,
        })

    output_path = Path(__file__).parent / "web" / "predictions.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
