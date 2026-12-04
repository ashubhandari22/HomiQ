"""Model training, hyperparameter tuning with GridSearchCV, and artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.evaluation import evaluate_model, extract_feature_importance


def train_decision_tree_with_gridsearch(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any], float]:
    """Train and tune a DecisionTreeRegressor pipeline using 5-fold GridSearchCV."""
    dt_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", DecisionTreeRegressor(random_state=random_state)),
        ]
    )

    param_grid = {
        "regressor__max_depth": [4, 6, 8, 10, 12, None],
        "regressor__min_samples_split": [2, 5, 10, 20],
        "regressor__min_samples_leaf": [1, 2, 4, 8],
        "regressor__criterion": ["squared_error", "absolute_error"],
    }

    grid_search = GridSearchCV(
        estimator=dt_pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1,
        verbose=0,
    )
    grid_search.fit(X_train, y_train)

    best_params = {
        k.replace("regressor__", ""): v for k, v in grid_search.best_params_.items()
    }
    return grid_search.best_estimator_, best_params, round(float(grid_search.best_score_), 4)


def train_comparison_models(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Train Linear Regression and Random Forest pipelines for baseline comparison."""
    models = {
        "Linear Regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", LinearRegression()),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    for model in models.values():
        model.fit(X_train, y_train)

    return models


def save_artifacts(
    best_dt_pipeline: Pipeline,
    report: dict[str, Any],
    model_path: str | Path,
    report_path: str | Path,
) -> None:
    """Persist the trained pipeline with Joblib and the evaluation report as JSON."""
    model_file = Path(model_path)
    report_file = Path(report_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_dt_pipeline, model_file)
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def build_training_report(
    best_dt_pipeline: Pipeline,
    best_params: dict[str, Any],
    cv_r2: float,
    comparison_models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cleaning_stats: dict[str, int],
    n_train: int,
    n_test: int,
) -> dict[str, Any]:
    """Evaluate all models on the test set and compile a structured report."""
    dt_preds = best_dt_pipeline.predict(X_test)
    dt_metrics = evaluate_model(y_test, dt_preds)

    model_comparison = [
        {"Model": "Decision Tree (Primary)", **dt_metrics},
    ]

    for name, pipeline in comparison_models.items():
        preds = pipeline.predict(X_test)
        metrics = evaluate_model(y_test, preds)
        model_comparison.append({"Model": name, **metrics})

    importance_df = extract_feature_importance(best_dt_pipeline, top_n=15)

    return {
        "primary_model": "DecisionTreeRegressor",
        "best_params": best_params,
        "cv_r2": cv_r2,
        "primary_metrics": dt_metrics,
        "model_comparison": model_comparison,
        "feature_importance": importance_df.to_dict(orient="records"),
        "cleaning_stats": cleaning_stats,
        "split_info": {"train_rows": n_train, "test_rows": n_test, "test_size": 0.2},
        "test_predictions": {
            "actual": [float(v) for v in y_test.tolist()],
            "predicted": [round(float(v), 2) for v in dt_preds.tolist()],
        },
    }
