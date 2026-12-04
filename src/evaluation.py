"""Regression evaluation metrics, explanations, and feature importance utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


def evaluate_model(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute R², MAE, MSE, and RMSE for regression predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "r2": round(r2, 4),
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
    }


def get_metric_explanations() -> dict[str, str]:
    """Return beginner-friendly explanations of standard regression evaluation metrics."""
    return {
        "R² Score": (
            "Measures how much of the variation in house prices is explained by the model. "
            "Closer to 1.0 means a better fit (e.g., 0.80 means 80% of price variance is explained)."
        ),
        "MAE (Mean Absolute Error)": (
            "The average Rupee (₹) difference between the actual sale price and the predicted price. "
            "Easier to interpret directly in INR."
        ),
        "MSE (Mean Squared Error)": (
            "The average of squared prediction errors. Squaring penalizes large errors heavily, "
            "making it useful during optimization."
        ),
        "RMSE (Root Mean Squared Error)": (
            "The square root of MSE, bringing the error back to INR (₹). Compared to MAE, RMSE gives "
            "higher weight to large mispredictions."
        ),
    }


def extract_feature_importance(pipeline: Pipeline, top_n: int = 15) -> pd.DataFrame:
    """Extract sorted feature importances from a fitted preprocessing + regressor pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()

    # Clean transformer prefixes like 'num__' and 'cat__' for readability
    clean_names = [name.split("__", 1)[-1] for name in feature_names]

    if hasattr(regressor, "feature_importances_"):
        importances = regressor.feature_importances_
    elif hasattr(regressor, "coef_"):
        importances = np.abs(regressor.coef_)
        total = importances.sum()
        if total > 0:
            importances = importances / total
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    importance_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return importance_df
