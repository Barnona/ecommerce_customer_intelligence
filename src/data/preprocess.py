from typing import Iterable

import pandas as pd


def basic_cleaning(
    df: pd.DataFrame,
    required_columns: Iterable[str] = ("customer_id",),
) -> pd.DataFrame:
    """Apply deterministic, model-independent cleaning to customer records."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    data = df.copy()
    data = data.drop_duplicates()
    missing_required = [column for column in required_columns if column not in data]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")
    data = data.dropna(how="all").reset_index(drop=True)
    for column in data.select_dtypes(include="object").columns:
        data[column] = data[column].astype("string").str.strip()
    return data
