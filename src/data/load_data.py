from pathlib import Path
import pandas as pd

def load_dataset(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)

if __name__ == "__main__":
    df = load_dataset("data/raw/E-commerce_Customer_Segmentation_2026.csv")
    print("Shape:", df.shape)
    print(df.head())
