"""Data loading, inspection, cleaning, and Scikit-learn preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET_COLUMN = "SalePrice"

NUMERIC_FEATURES = [
    "GrLivArea",
    "LotArea",
    "BedroomAbvGr",
    "FullBath",
    "YearBuilt",
    "YearRemodAdd",
    "GarageCars",
    "OverallQual",
    "OverallCond",
    "TotalBsmtSF",
]

CATEGORICAL_FEATURES = ["Neighborhood", "HouseStyle"]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_DESCRIPTIONS = {
    "GrLivArea": "Above-grade (ground) living area in square feet.",
    "LotArea": "Total lot / plot size in square feet.",
    "BedroomAbvGr": "Number of bedrooms above basement level.",
    "FullBath": "Number of full bathrooms above grade.",
    "Neighborhood": "Physical neighborhood location within Ames, Iowa.",
    "HouseStyle": "Number of stories / dwelling style (e.g., 1Story, 2Story).",
    "YearBuilt": "Original construction year of the property.",
    "YearRemodAdd": "Year of last remodel or renovation (same as YearBuilt if none).",
    "GarageCars": "Size of garage in car capacity.",
    "OverallQual": "Overall material and finish quality (1 = Very Poor, 10 = Very Excellent).",
    "OverallCond": "Overall condition rating of the house (1 = Very Poor, 10 = Very Excellent).",
    "TotalBsmtSF": "Total square feet of basement area.",
    "SalePrice": "Property sale price in USD (target variable).",
}

HOUSE_STYLE_NAMES = {
    "1Story": "One Story (Single Floor)",
    "2Story": "Two Story (Double Floor)",
    "1.5Fin": "One and Half Story (Finished)",
    "1.5Unf": "One and Half Story (Unfinished)",
    "2.5Fin": "Two and Half Story (Finished)",
    "2.5Unf": "Two and Half Story (Unfinished)",
    "SFoyer": "Split Foyer",
    "SLvl": "Split Level",
}

NEIGHBORHOOD_NAMES = {
    "Blmngtn": "Bloomington Heights",
    "Blueste": "Bluestem",
    "BrDale": "Briardale",
    "BrkSide": "Brookside",
    "ClearCr": "Clear Creek",
    "CollgCr": "College Creek",
    "Crawfor": "Crawford",
    "Edwards": "Edwards",
    "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT and Rail Road",
    "MeadowV": "Meadow Village",
    "Mitchel": "Mitchell",
    "NAmes": "North Ames",
    "NPkVill": "Northpark Villa",
    "NWAmes": "Northwest Ames",
    "NoRidge": "Northridge",
    "NridgHt": "Northridge Heights",
    "OldTown": "Old Town",
    "SWISU": "South & West of Iowa State University",
    "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West",
    "Somerst": "Somerset",
    "StoneBr": "Stone Brook",
    "Timber": "Timberland",
    "Veenker": "Veenker",
}


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the housing dataset from a CSV file and validate core columns."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Please place housing.csv in the data/ directory."
        )
    df = pd.read_csv(path)
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")
    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural and missing-value diagnostics for the dataset."""
    missing_counts = df.isnull().sum()
    missing_df = (
        pd.DataFrame(
            {
                "Column": missing_counts.index,
                "Missing Count": missing_counts.values,
                "Missing %": (missing_counts.values / len(df) * 100).round(2),
                "Data Type": df.dtypes.astype(str).values,
            }
        )
        .query("`Missing Count` > 0")
        .sort_values("Missing Count", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "duplicate_count": int(df.duplicated().sum()),
        "missing_table": missing_df,
        "total_missing_cells": int(df.isnull().sum().sum()),
    }


def clean_dataset(df: pd.DataFrame, remove_outliers: bool = True) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove duplicates, rows with missing target, and extreme Ames living-area outliers."""
    cleaned = df.copy()
    initial_rows = len(cleaned)

    cleaned = cleaned.drop_duplicates()
    after_dedup = len(cleaned)

    cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
    after_target = len(cleaned)

    outliers_removed = 0
    if remove_outliers:
        # Standard Ames Housing partial-sale outliers: huge living area (>4000 sq ft) with low price (<$300k)
        outlier_mask = (cleaned["GrLivArea"] > 4000) & (cleaned[TARGET_COLUMN] < 300000)
        outliers_removed = int(outlier_mask.sum())
        cleaned = cleaned.loc[~outlier_mask].reset_index(drop=True)

    stats = {
        "initial_rows": initial_rows,
        "duplicates_removed": initial_rows - after_dedup,
        "missing_target_removed": after_dedup - after_target,
        "outliers_removed": outliers_removed,
        "final_rows": len(cleaned),
    }
    return cleaned, stats


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Create a ColumnTransformer with imputation for numeric and one-hot encoding for categorical."""
    num_cols = numeric_features or NUMERIC_FEATURES
    cat_cols = categorical_features or CATEGORICAL_FEATURES

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )


def split_features_target(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate independent features X and dependent target y."""
    cols = feature_cols or FEATURE_COLUMNS
    X = df[cols].copy()
    y = df[target_col].copy()
    return X, y


def get_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into reproducible training and testing sets."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
