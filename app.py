
from flask import Flask, render_template, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained ML model
data = joblib.load("gold_model.pkl")

model = data["model"]
features = data["features"]
latest_features = data["latest_features"]
latest_date = data["latest_date"]
latest_close = data["latest_close"]


# Home page
@app.route("/")
def home():
    return render_template(
        "index.html",
        price=latest_close,
        date=latest_date
    )


# Prediction page
@app.route("/predict")
def predict():
    return render_template("predict.html")


# Result page
@app.route("/result")
def result():
    prediction = model.predict(latest_features[features])[0]

    if prediction == "Increase":
        message = "Gold Price May Increase"
    else:
        message = "Gold Price May Decrease"

    return render_template(
        "result.html",
        prediction=prediction,
        message=message,
        price=latest_close,
        date=latest_date
    )


# Historical gold price chart data

# Gold Market Statistics
@app.route("/gold-stats")
def gold_stats():

    df = pd.read_csv("gold_price.csv")

    close_col = next(
        (c for c in df.columns if str(c).strip().lower() == "close"),
        None
    )

    if close_col is None:
        return jsonify({"error": "Close column not found"}), 400

    df[close_col] = pd.to_numeric(df[close_col], errors="coerce")
    prices = df[close_col].dropna()

    return jsonify({
        "highest": round(float(prices.max()), 2),
        "lowest": round(float(prices.min()), 2),
        "average": round(float(prices.mean()), 2)
    })



@app.route("/gold-data")
def gold_data():

    df = pd.read_csv("gold_price.csv")

    # Find date and closing price columns
    date_col = next(
        (c for c in df.columns if str(c).strip().lower() == "date"),
        None
    )

    close_col = next(
        (c for c in df.columns if str(c).strip().lower() == "close"),
        None
    )

    if date_col is None or close_col is None:
        return jsonify({
            "error": "Date or Close column not found",
            "columns": list(df.columns)
        }), 400

    # Clean the data
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[close_col] = pd.to_numeric(df[close_col], errors="coerce")

    df = df.dropna(subset=[date_col, close_col])
    df = df.sort_values(date_col)

    return jsonify({
        "dates": df[date_col].dt.strftime("%Y-%m-%d").tolist(),
        "prices": df[close_col].tolist()
    })


if __name__ == "__main__":
    app.run(debug=True)
