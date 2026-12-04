"""Main training entry point for HomiQ."""

from __future__ import annotations

from pathlib import Path

from src.model_training import (
    build_training_report,
    save_artifacts,
    train_comparison_models,
    train_decision_tree_with_gridsearch,
)
from src.preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
    clean_dataset,
    get_train_test_split,
    inspect_dataset,
    load_dataset,
    split_features_target,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "housing.csv"
MODEL_PATH = BASE_DIR / "models" / "house_price_model.pkl"
REPORT_PATH = BASE_DIR / "models" / "evaluation_report.json"


def main() -> None:
    """Run data inspection, preprocessing, model training, evaluation, and saving."""
    print("1. Loading dataset...")
    df = load_dataset(DATA_PATH)
    info = inspect_dataset(df)
    print(f"   Dataset shape: {info['shape']}")
    print(f"   Duplicate rows: {info['duplicate_count']}")
    print(f"   Total missing cells across all 81 columns: {info['total_missing_cells']}")

    print("\n2. Cleaning dataset...")
    cleaned_df, cleaning_stats = clean_dataset(df, remove_outliers=True)
    print(f"   Cleaning summary: {cleaning_stats}")

    print("\n3. Splitting features and target (80:20 train-test split)...")
    X, y = split_features_target(cleaned_df, FEATURE_COLUMNS, TARGET_COLUMN)
    X_train, X_test, y_train, y_test = get_train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"   Training samples: {len(X_train)} | Testing samples: {len(X_test)}")

    print("\n4. Building preprocessing pipeline & tuning DecisionTreeRegressor via GridSearchCV...")
    preprocessor = build_preprocessor()
    best_dt_pipeline, best_params, cv_r2 = train_decision_tree_with_gridsearch(
        preprocessor, X_train, y_train, random_state=42
    )
    print(f"   Best Decision Tree Params: {best_params}")
    print(f"   Best 5-Fold CV R²: {cv_r2}")

    print("\n5. Training comparison models (Linear Regression & Random Forest)...")
    comparison_models = train_comparison_models(
        build_preprocessor(), X_train, y_train, random_state=42
    )

    print("\n6. Evaluating on test set...")
    report = build_training_report(
        best_dt_pipeline=best_dt_pipeline,
        best_params=best_params,
        cv_r2=cv_r2,
        comparison_models=comparison_models,
        X_test=X_test,
        y_test=y_test,
        cleaning_stats=cleaning_stats,
        n_train=len(X_train),
        n_test=len(X_test),
    )

    for row in report["model_comparison"]:
        print(
            f"   - {row['Model']}: R²={row['r2']:.4f}, "
            f"MAE=${row['mae']:,.2f}, RMSE=${row['rmse']:,.2f}"
        )

    print("\n7. Saving trained pipeline and evaluation report...")
    save_artifacts(best_dt_pipeline, report, MODEL_PATH, REPORT_PATH)
    import joblib
    rf_path = BASE_DIR / "models" / "rf_model.pkl"
    joblib.dump(comparison_models["Random Forest"], rf_path)
    print(f"   Saved model pipeline -> {MODEL_PATH}")
    print(f"   Saved Random Forest pipeline -> {rf_path}")
    print(f"   Saved evaluation report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
