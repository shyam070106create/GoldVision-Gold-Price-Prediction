
import pandas as pd
import yfinance as yf
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("GOLD PRICE MODEL UPDATE STARTED")

# STEP 1: Download latest available gold data
print("Downloading latest gold market data...")

gold = yf.download(
    "GC=F",
    period="max",
    interval="1d",
    auto_adjust=False,
    progress=False
)

if gold.empty:
    raise ValueError("Gold data download failed. Check internet connection.")

# Handle Yahoo Finance MultiIndex columns
if isinstance(gold.columns, pd.MultiIndex):
    gold.columns = gold.columns.get_level_values(0)

# STEP 2: Prepare dataset
df = gold.reset_index()

df = df.rename(columns={
    "Date": "Date",
    "Datetime": "Date"
})

required_columns = [
    "Date", "Open", "High", "Low",
    "Close", "Volume"
]

df = df[required_columns].copy()

df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)

for col in required_columns[1:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=required_columns)
df = df.drop_duplicates(subset=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Save updated CSV
df.to_csv("gold_price.csv", index=False)

print("CSV updated successfully!")
print("Latest dataset date:", df["Date"].iloc[-1])

# STEP 3: Create ML features
df["Previous_Close"] = df["Close"].shift(1)
df["Return_1d"] = df["Close"].pct_change()
df["Return_5d"] = df["Close"].pct_change(5)
df["MA_5"] = df["Close"].rolling(5).mean()
df["MA_10"] = df["Close"].rolling(10).mean()
df["Volatility_5"] = df["Return_1d"].rolling(5).std()

# STEP 4: Create target
df["Target"] = (
    df["Close"].shift(-1) > df["Close"]
).astype(float)

df.loc[df["Close"].shift(-1).isna(), "Target"] = float("nan")

df["Target"] = df["Target"].map({
    1.0: "Increase",
    0.0: "Decrease"
})

# STEP 5: Select features
features = [
    "Open", "High", "Low", "Close", "Volume",
    "Previous_Close", "Return_1d", "Return_5d",
    "MA_5", "MA_10", "Volatility_5"
]

training_data = df.dropna(
    subset=features + ["Target"]
).copy()

if len(training_data) < 30:
    raise ValueError("Not enough data to train the model.")

# STEP 6: Split training and testing data
split = int(len(training_data) * 0.80)

X_train = training_data[features].iloc[:split]
X_test = training_data[features].iloc[split:]

y_train = training_data["Target"].iloc[:split]
y_test = training_data["Target"].iloc[split:]

# STEP 7: Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# STEP 8: Check accuracy
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy * 100, "%")

# STEP 9: Train final model
final_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

final_model.fit(training_data[features], training_data["Target"])

# STEP 10: Get latest available features
latest_features = df.dropna(
    subset=features
).iloc[[-1]]

latest_date = latest_features["Date"].iloc[0]
latest_close = float(latest_features["Close"].iloc[0])

# STEP 11: Save updated model
joblib.dump({
    "model": final_model,
    "features": features,
    "latest_features": latest_features[features],
    "latest_date": str(latest_date.date()),
    "latest_close": latest_close,
    "accuracy": accuracy
}, "gold_model.pkl")

print("--------------------------------")
print("MODEL UPDATED SUCCESSFULLY!")
print("Latest Date:", latest_date.date())
print("Latest Gold Price:", latest_close)
print("Model Accuracy:", accuracy * 100, "%")
print("--------------------------------")

print("GOLD PRICE MODEL UPDATE COMPLETED")

