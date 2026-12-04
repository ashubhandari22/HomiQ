# Predicting House Prices Based on Features Using Machine Learning

**HousePrice AI – Smart Property Price Predictor** is an end-to-end Machine Learning web application that estimates residential property sale prices from key structural and neighborhood attributes using **Decision Tree Regression** and **Streamlit**.

---

## 1. Introduction
Accurate property valuation is critical for buyers, sellers, real estate agents, and mortgage lenders. Traditional appraisals rely heavily on manual comparisons and subjective judgment. **HousePrice AI** applies supervised Machine Learning to historical property sales data to deliver fast, transparent, and data-driven price estimates.

## 2. Problem Statement
Given a property's physical characteristics (living area, bedrooms, bathrooms, basement area, garage capacity, overall quality, year built) and location (`Neighborhood`), predict its fair market selling price (`SalePrice`) in USD.

## 3. Project Objectives
- Load and audit a real-world residential housing dataset (`SalePrice` target).
- Clean data and build a reproducible Scikit-learn `Pipeline` + `ColumnTransformer` preprocessing workflow.
- Perform Exploratory Data Analysis (EDA) with Matplotlib, Seaborn, and Plotly.
- Train and tune a **DecisionTreeRegressor** using `GridSearchCV` (80:20 train-test split) and benchmark against Linear Regression and Random Forest.
- Evaluate models using R², MAE, MSE, and RMSE.
- Deploy the persisted Joblib pipeline in a multi-page interactive **Streamlit** dashboard.

## 4. Dataset Information & Source
- **Dataset:** Ames Housing Dataset (Kaggle *House Prices: Advanced Regression Techniques* `train.csv`)
- **Records & Columns:** 1,460 property records, 81 columns (79 features + `Id` + `SalePrice`)
- **Target Variable:** `SalePrice` (USD, ranging from \$34,900 to \$755,000; median \$163,000)
- **Core Model Features (8):**
  - `GrLivArea`: Above-grade living area (sq ft)
  - `BedroomAbvGr`: Bedrooms above basement level
  - `FullBath`: Full bathrooms above grade
  - `Neighborhood`: Physical location within Ames, Iowa (25 neighborhoods)
  - `YearBuilt`: Original construction year
  - `GarageCars`: Garage capacity in cars
  - `OverallQual`: Overall material and finish quality (1–10)
  - `TotalBsmtSF`: Total basement area (sq ft)

## 5. Libraries & Technologies Used
- **Language:** Python 3
- **Data Analysis:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** Scikit-learn (`DecisionTreeRegressor`, `GridSearchCV`, `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `LinearRegression`, `RandomForestRegressor`)
- **Model Persistence:** Joblib
- **Web Application:** Streamlit

## 6. Data Preprocessing Methodology
1. **Deduplication & Target Validation:** Verified 0 duplicate rows and 0 missing `SalePrice` values.
2. **Outlier Handling:** Removed 2 well-known Ames partial-sale outliers (`GrLivArea > 4000` sq ft with `SalePrice < $300,000`), leaving 1,458 records.
3. **Train-Test Split:** 80:20 split (`1,166` training rows, `292` testing rows, `random_state=42`).
4. **ColumnTransformer Pipeline:**
   - Numerical features: `SimpleImputer(strategy="median")`
   - Categorical feature (`Neighborhood`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`

## 7. Key EDA Findings
- `SalePrice` is right-skewed with a median of \$163,000.
- `OverallQual` (r = 0.79) and `GrLivArea` (r = 0.71) have the strongest positive linear correlations with `SalePrice`.
- Location creates sharp price tiers: `NoRidge`, `NridgHt`, and `StoneBr` average above \$300,000, while `MeadowV` and `IDOTRR` average near \$100,000.

## 8. Machine Learning Algorithm
The primary model is **Decision Tree Regression (`DecisionTreeRegressor`)**, which partitions the feature space using interpretable if-else split rules. Hyperparameters were tuned via 5-fold `GridSearchCV`:
- `criterion`: `squared_error`
- `max_depth`: `8`
- `min_samples_split`: `10`
- `min_samples_leaf`: `4`

## 9. Evaluation Results (Test Set: 292 Properties)
| Model | R² Score | MAE (USD) | RMSE (USD) |
| :--- | :---: | :---: | :---: |
| **Decision Tree (Primary)** | **0.7235** | **\$25,012.56** | **\$39,079.11** |
| Linear Regression (Baseline) | 0.8365 | \$22,362.80 | \$30,056.69 |
| Random Forest (Comparison) | 0.8694 | \$18,669.71 | \$26,854.06 |

*5-Fold Cross-Validation R² (Decision Tree): `0.7923`*

## 10. Application Screenshots
Run the Streamlit app locally to view the 5 interactive pages:
- **Home Dashboard** (KPI cards, dataset overview, feature guide)
- **Explore Dataset** (Data preview, missing value analysis, 7 interactive Plotly charts)
- **House Price Prediction** (Interactive valuation form + market comparison chart)
- **Model Performance** (Metrics, model comparison, Actual vs Predicted, residuals, feature importance)
- **About Project** (Architecture, methodology, and future scope)

## 11. Installation & Running Locally
```bash
# 1. Navigate to the project folder
cd house-price-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain the model
python train.py

# 4. Launch the Streamlit web app
streamlit run app.py
```

## 12. Future Scope
- Add more structural features (lot area, remodel year, exterior quality, fireplaces).
- Add per-prediction SHAP / decision-path explainability.
- Support batch CSV property valuation uploads.
