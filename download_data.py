
import yfinance as yf
import pandas as pd

print("Downloading Gold Price Dataset...")

gold = yf.download(
    "GC=F",
    start="2015-01-01",
    end="2026-12-17",
    progress=False
)

# Handle multiple column levels
if isinstance(gold.columns, pd.MultiIndex):
    gold.columns = gold.columns.get_level_values(0)

# Convert index into Date column
gold = gold.reset_index()

# Save CSV file
gold.to_csv("gold_price.csv", index=False)

print("Dataset downloaded successfully!")
print("Total rows:", len(gold))
print(gold.head())
