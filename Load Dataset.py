
import pandas as pd
from pathlib import Path

# Load Dataset
BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "data" / "Data.csv"

df = pd.read_csv(file_path)

print("Dataset Loaded Successfully!")

# Display Dataset
print(df.head())
print("\nDataset Shape:")
print(df.shape)

# Convert Date
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
    dayfirst=True
)

# Dataset Information
print("\nDataset Information")

print("Start Date:", df["date"].min())
print("End Date:", df["date"].max())

print("Total Records:", len(df))

print(
    "Total Years:",
    df["date"].max().year - df["date"].min().year
)
