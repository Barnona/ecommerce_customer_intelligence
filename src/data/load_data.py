from pathlib import Path
from typing import Union

import pandas as pd


def project_root() -> Path:
    """Return the repository root independently of the current working directory."""
    return Path(__file__).resolve().parents[2]


def project_path(path: Union[str, Path]) -> Path:
    """Resolve a project-relative path while preserving absolute paths."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else project_root() / candidate


def load_dataset(path: Union[str, Path]) -> pd.DataFrame:
    path = project_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a CSV dataset, got: {path.suffix}")
    data = pd.read_csv(path)
    if data.empty:
        raise ValueError(f"Dataset is empty: {path}")
    return data

if __name__ == "__main__":
    df = load_dataset("data/raw/E-commerce_Customer_Segmentation_2026.csv")
    print("Shape:", df.shape)
    print(df.head())
