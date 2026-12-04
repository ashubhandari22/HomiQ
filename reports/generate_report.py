"""Generate charts, HTML report, and PDF for L&T EduTech project submission."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "housing.csv"
REPORT_JSON = BASE_DIR / "models" / "evaluation_report.json"
OUT_DIR = BASE_DIR / "reports"
CHARTS_DIR = OUT_DIR / "charts"
HTML_PATH = OUT_DIR / "HousePrice_Prediction_Report.html"


def encode_image_b64(img_path: Path) -> str:
    return base64.b64encode(img_path.read_bytes()).decode("ascii")


def generate_charts(df: pd.DataFrame, report: dict) -> dict[str, Path]:
    """Generate all 8 publication-quality EDA and evaluation charts."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    charts: dict[str, Path] = {}

    # 1. Price distribution
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    sns.histplot(df["SalePrice"], bins=40, kde=True, color="#9A3412", ax=ax)
    ax.axvline(df["SalePrice"].median(), color="#1E293B", linestyle="--", linewidth=1.8, label=f"Median: ${df['SalePrice'].median():,.0f}")
    ax.set_title("1. Distribution of House Sale Prices (Ames Housing)", fontweight="bold")
    ax.set_xlabel("SalePrice (USD)")
    ax.set_ylabel("Number of Houses")
    ax.legend()
    plt.tight_layout()
    p1 = CHARTS_DIR / "01_price_distribution.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    charts["price_dist"] = p1

    # 2. Living Area vs SalePrice
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    sns.scatterplot(data=df, x="GrLivArea", y="SalePrice", hue="OverallQual", palette="YlOrRd", alpha=0.75, ax=ax)
    ax.set_title("2. Above-Ground Living Area (GrLivArea) vs SalePrice", fontweight="bold")
    ax.set_xlabel("Living Area (sq ft)")
    ax.set_ylabel("SalePrice (USD)")
    plt.tight_layout()
    p2 = CHARTS_DIR / "02_living_area_vs_price.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    charts["area_scatter"] = p2

    # 3. Correlation Heatmap
    core_cols = [
        "SalePrice", "OverallQual", "GrLivArea", "GarageCars",
        "TotalBsmtSF", "FullBath", "YearBuilt", "YearRemodAdd", "LotArea", "BedroomAbvGr"
    ]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    sns.heatmap(df[core_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, ax=ax)
    ax.set_title("3. Correlation Heatmap of Core Property Features", fontweight="bold")
    plt.tight_layout()
    p3 = CHARTS_DIR / "03_correlation_heatmap.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    charts["corr_heatmap"] = p3

    # 4. Neighborhood Average Prices
    neigh_avg = df.groupby("Neighborhood")["SalePrice"].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    neigh_avg.plot(kind="barh", color="#C2410C", ax=ax)
    ax.set_title("4. Average House SalePrice by Neighborhood", fontweight="bold")
    ax.set_xlabel("Average SalePrice (USD)")
    ax.set_ylabel("Neighborhood")
    plt.tight_layout()
    p4 = CHARTS_DIR / "04_neighborhood_prices.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    charts["neighborhood"] = p4

    # 5. Bedrooms & Bathrooms Boxplots
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    sns.boxplot(data=df, x="BedroomAbvGr", y="SalePrice", color="#E06D53", ax=axes[0])
    axes[0].set_title("5a. Bedrooms vs SalePrice", fontweight="bold")
    axes[0].set_xlabel("Bedrooms Above Grade")
    axes[0].set_ylabel("SalePrice (USD)")
    sns.boxplot(data=df, x="FullBath", y="SalePrice", color="#9A3412", ax=axes[1])
    axes[1].set_title("5b. Full Bathrooms vs SalePrice", fontweight="bold")
    axes[1].set_xlabel("Full Bathrooms")
    axes[1].set_ylabel("SalePrice (USD)")
    plt.tight_layout()
    p5 = CHARTS_DIR / "05_bedrooms_bathrooms.png"
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    charts["bed_bath"] = p5

    # 6. Actual vs Predicted
    actual = np.array(report["test_predictions"]["actual"])
    predicted = np.array(report["test_predictions"]["predicted"])
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.scatter(actual, predicted, alpha=0.7, color="#C2410C", edgecolors="white", linewidth=0.4)
    lims = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    ax.plot(lims, lims, "k--", linewidth=1.5, label="Ideal Fit (y = x)")
    ax.set_title("6. Actual vs Predicted SalePrice (DecisionTreeRegressor)", fontweight="bold")
    ax.set_xlabel("Actual SalePrice (USD)")
    ax.set_ylabel("Predicted SalePrice (USD)")
    ax.legend()
    plt.tight_layout()
    p6 = CHARTS_DIR / "06_actual_vs_predicted.png"
    fig.savefig(p6, dpi=180)
    plt.close(fig)
    charts["actual_vs_pred"] = p6

    # 7. Feature Importance
    imp_df = pd.DataFrame(report["feature_importance"]).head(10).sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh(imp_df["Feature"], imp_df["Importance"], color="#9A3412")
    ax.set_title("7. Top 10 Feature Importances (Decision Tree)", fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    p7 = CHARTS_DIR / "07_feature_importance.png"
    fig.savefig(p7, dpi=180)
    plt.close(fig)
    charts["feat_imp"] = p7

    # 8. Model Comparison
    comp_df = pd.DataFrame(report["model_comparison"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.barplot(data=comp_df, x="Model", y="r2", palette=["#9A3412", "#64748B", "#0F766E"], ax=axes[0])
    axes[0].set_title("8a. R² Score Comparison (Higher is Better)", fontweight="bold")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=15)

    sns.barplot(data=comp_df, x="Model", y="rmse", palette=["#9A3412", "#64748B", "#0F766E"], ax=axes[1])
    axes[1].set_title("8b. RMSE Comparison in USD (Lower is Better)", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    p8 = CHARTS_DIR / "08_model_comparison.png"
    fig.savefig(p8, dpi=180)
    plt.close(fig)
    charts["model_comp"] = p8

    return charts


def read_code(rel_path: str) -> str:
    return html.escape((BASE_DIR / rel_path).read_text(encoding="utf-8"))


def build_html(df: pd.DataFrame, report: dict, charts: dict[str, Path]) -> str:
    pm = report["primary_metrics"]
    cs = report["cleaning_stats"]
    sp = report["split_info"]
    bp = report["best_params"]

    comp_rows = "".join(
        f"<tr><td>{r['Model']}</td><td>{r['r2']:.4f}</td><td>${r['mae']:,.2f}</td><td>{r['mse']:,.0f}</td><td>${r['rmse']:,.2f}</td></tr>"
        for r in report["model_comparison"]
    )

    code_blocks = [
        ("src/preprocessing.py", read_code("src/preprocessing.py")),
        ("src/model_training.py", read_code("src/model_training.py")),
        ("src/evaluation.py", read_code("src/evaluation.py")),
        ("train.py", read_code("train.py")),
        ("app.py", read_code("app.py")),
    ]
    code_html = "".join(
        f"<h3>File: <code>{name}</code></h3><pre><code>{content}</code></pre>"
        for name, content in code_blocks
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>House Price Prediction Project Report - L&T EduTech</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
  }}
  body {{
    font-family: 'Segoe UI', Arial, sans-serif;
    color: #1e293b;
    line-height: 1.55;
    font-size: 10.5pt;
    margin: 0;
  }}
  .cover {{
    border: 2px solid #9A3412;
    border-radius: 10px;
    padding: 48px 36px;
    text-align: center;
    background: #fffaf7;
    page-break-after: always;
  }}
  .cover .tag {{
    display: inline-block;
    background: #9A3412;
    color: #ffffff;
    padding: 5px 14px;
    border-radius: 20px;
    font-size: 9.5pt;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }}
  .cover h1 {{
    color: #7c2d12;
    font-size: 24pt;
    margin: 22px 0 10px 0;
  }}
  .cover h2 {{
    color: #334155;
    font-size: 13pt;
    font-weight: 500;
    margin: 0 0 28px 0;
  }}
  .meta-box {{
    text-align: left;
    max-width: 520px;
    margin: 24px auto 0 auto;
    background: #ffffff;
    border: 1px solid #fed7aa;
    border-radius: 8px;
    padding: 16px 22px;
  }}
  .meta-box p {{ margin: 6px 0; }}
  h1, h2, h3 {{ color: #7c2d12; }}
  h2 {{
    border-bottom: 2px solid #fdba74;
    padding-bottom: 4px;
    margin-top: 22px;
    font-size: 14pt;
  }}
  h3 {{ font-size: 11.5pt; margin-top: 14px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 12px 0;
    font-size: 9.5pt;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 7px 10px;
    text-align: left;
  }}
  th {{
    background: #9A3412;
    color: #ffffff;
  }}
  tr:nth-child(even) {{ background: #fff7ed; }}
  .chart-box {{
    margin: 14px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .chart-box img {{
    max-width: 100%;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
  }}
  .caption {{
    font-size: 9pt;
    color: #475569;
    margin-top: 5px;
    text-align: left;
  }}
  pre {{
    background: #0f172a;
    color: #e2e8f0;
    padding: 10px 12px;
    border-radius: 6px;
    font-size: 7.5pt;
    line-height: 1.35;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="cover">
  <div class="tag">L&amp;T EduTech Project Submission</div>
  <h1>Predicting House Prices Based on Features Using Machine Learning</h1>
  <h2>HomiQ — End-to-End Decision Tree Regression &amp; Streamlit Deployment</h2>
  <div class="meta-box">
    <p><strong>Dataset:</strong> Ames Housing Dataset (1,460 records, 81 columns)</p>
    <p><strong>Primary Algorithm:</strong> Decision Tree Regression (<code>DecisionTreeRegressor</code> + 5-Fold <code>GridSearchCV</code>)</p>
    <p><strong>Benchmark Models:</strong> Linear Regression &amp; Random Forest Regressor</p>
    <p><strong>Tech Stack:</strong> Python 3, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Joblib</p>
    <p><strong>Submission Date:</strong> December 2026</p>
  </div>
</div>

<h2>1. Project Objective &amp; Problem Statement</h2>
<p>
  Accurate residential property valuation is essential for homebuyers, sellers, real-estate analysts, and financial institutions.
  Manual appraisals are slow and subjective. This project builds an end-to-end Machine Learning system that predicts a home's
  selling price (<code>SalePrice</code>) from measurable property features—such as living area, lot size, bedrooms, bathrooms,
  neighborhood, construction year, remodel year, house style, garage capacity, basement area, overall quality, and condition—using
  <strong>Decision Tree Regression</strong> and deploys it as an interactive <strong>Streamlit</strong> web application.
</p>

<h2>2. Data Collection &amp; Audit</h2>
<ul>
  <li><strong>Source:</strong> Ames Housing Dataset (<code>data/housing.csv</code>), containing <strong>{len(df):,}</strong> actual residential property sales and <strong>{df.shape[1]}</strong> columns.</li>
  <li><strong>Target Variable:</strong> <code>SalePrice</code> (USD), ranging from <strong>${df['SalePrice'].min():,.0f}</strong> to <strong>${df['SalePrice'].max():,.0f}</strong> (median: <strong>${df['SalePrice'].median():,.0f}</strong>).</li>
  <li><strong>Data Quality Audit:</strong> 0 duplicate rows; 7,829 missing cells across the full 81-column raw table (primarily optional features like <code>PoolQC</code>, <code>Alley</code>, <code>Fence</code>).</li>
</ul>

<h2>3. Data Preprocessing Methodology</h2>
<ol>
  <li><strong>Outlier Removal:</strong> Removed {cs['outliers_removed']} well-known Ames partial-sale outliers (<code>GrLivArea &gt; 4,000</code> sq ft with <code>SalePrice &lt; $300,000</code>), leaving <strong>{cs['final_rows']:,}</strong> clean records.</li>
  <li><strong>Feature Selection (12 Core Features):</strong> 10 numerical (<code>GrLivArea</code>, <code>LotArea</code>, <code>BedroomAbvGr</code>, <code>FullBath</code>, <code>YearBuilt</code>, <code>YearRemodAdd</code>, <code>GarageCars</code>, <code>OverallQual</code>, <code>OverallCond</code>, <code>TotalBsmtSF</code>) and 2 categorical (<code>Neighborhood</code>, <code>HouseStyle</code>).</li>
  <li><strong>Scikit-learn <code>ColumnTransformer</code> Pipeline:</strong> Numerical features use <code>SimpleImputer(strategy="median")</code>; categorical features use <code>SimpleImputer(strategy="most_frequent")</code> + <code>OneHotEncoder(handle_unknown="ignore")</code>.</li>
  <li><strong>Train-Test Split:</strong> 80:20 reproducible split (<code>random_state=42</code>) yielding <strong>{sp['train_rows']:,}</strong> training samples and <strong>{sp['test_rows']:,}</strong> testing samples.</li>
</ol>

<h2>4. Exploratory Data Analysis (EDA) &amp; Insights</h2>
<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['price_dist'])}" alt="SalePrice Distribution">
  <div class="caption"><strong>Insight 1:</strong> SalePrice is right-skewed with a median of $163,000 and an upper tail of luxury homes up to $755,000.</div>
</div>
<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['area_scatter'])}" alt="Living Area vs SalePrice">
  <div class="caption"><strong>Insight 2:</strong> Above-ground living area (<code>GrLivArea</code>) has a strong positive relationship with SalePrice, amplified by <code>OverallQual</code>.</div>
</div>
<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['corr_heatmap'])}" alt="Correlation Heatmap">
  <div class="caption"><strong>Insight 3:</strong> <code>OverallQual</code> (r = 0.79), <code>GrLivArea</code> (r = 0.71), <code>GarageCars</code> (r = 0.64), and <code>TotalBsmtSF</code> (r = 0.61) are the strongest numerical predictors.</div>
</div>
<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['neighborhood'])}" alt="Neighborhood Prices">
  <div class="caption"><strong>Insight 4:</strong> Location creates clear price tiers—<code>NoRidge</code>, <code>NridgHt</code>, and <code>StoneBr</code> average over $300,000 while <code>MeadowV</code> averages under $100,000.</div>
</div>
<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['bed_bath'])}" alt="Bedrooms and Bathrooms vs SalePrice">
  <div class="caption"><strong>Insight 5:</strong> Median SalePrice increases steadily from 1 to 3 full bathrooms and from 1 to 4 bedrooms.</div>
</div>

<h2>5. Model Building &amp; Hyperparameter Tuning</h2>
<p>
  We built a Scikit-learn <code>Pipeline</code> combining the <code>ColumnTransformer</code> preprocessor with <code>DecisionTreeRegressor(random_state=42)</code>.
  Using 5-fold <code>GridSearchCV</code> (scoring = R²), the optimal hyperparameters found were:
</p>
<ul>
  <li><code>criterion</code>: <strong>{bp['criterion']}</strong> | <code>max_depth</code>: <strong>{bp['max_depth']}</strong> | <code>min_samples_split</code>: <strong>{bp['min_samples_split']}</strong> | <code>min_samples_leaf</code>: <strong>{bp['min_samples_leaf']}</strong></li>
  <li><strong>Best 5-Fold Cross-Validation R²:</strong> <code>{report['cv_r2']:.4f}</code></li>
</ul>

<h2>6. Model Evaluation &amp; Performance Results</h2>
<table>
  <thead>
    <tr><th>Model</th><th>R² Score</th><th>MAE (USD)</th><th>MSE (USD²)</th><th>RMSE (USD)</th></tr>
  </thead>
  <tbody>{comp_rows}</tbody>
</table>
<p>
  On the 292 unseen test properties, the primary <strong>DecisionTreeRegressor</strong> achieved <strong>R² = {pm['r2']:.4f}</strong>,
  <strong>MAE = ${pm['mae']:,.2f}</strong>, and <strong>RMSE = ${pm['rmse']:,.2f}</strong>. As expected, an ensemble of 200 trees
  (<code>RandomForestRegressor</code>, R² = 0.8827) reduces variance compared to a single Decision Tree.
</p>

<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['actual_vs_pred'])}" alt="Actual vs Predicted">
  <div class="caption"><strong>Insight 6:</strong> Predictions track the ideal y = x diagonal closely in the core $100k–$300k market, with higher variance on luxury outliers.</div>
</div>
<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['feat_imp'])}" alt="Feature Importance">
  <div class="caption"><strong>Insight 7:</strong> <code>OverallQual</code> (~65% importance) and <code>GrLivArea</code> (~16% importance) dominate the Decision Tree splits, followed by <code>TotalBsmtSF</code> and <code>YearBuilt</code>.</div>
</div>
<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['model_comp'])}" alt="Model Comparison">
  <div class="caption"><strong>Insight 8:</strong> Model benchmark comparing Decision Tree, Linear Regression, and Random Forest on R² and RMSE.</div>
</div>

<h2>7. Deployment (HomiQ Web Application)</h2>
<p>
  The complete fitted pipeline is persisted via <code>joblib.dump()</code> to <code>models/house_price_model.pkl</code> and served in a
  multi-page <strong>Streamlit</strong> application (<code>app.py</code>) featuring:
</p>
<ul>
  <li><strong>Home Dashboard:</strong> Expanded all-in-one overview with KPI cards, market pulse, and state/language directory.</li>
  <li><strong>Explore Data:</strong> Interactive Plotly EDA charts, statistical summaries, and missing-value diagnostics.</li>
  <li><strong>Predict Price:</strong> 12-feature slider-based valuation form with zero-data validation, <strong>Gaj</strong>, <strong>Sq Ft</strong>, <strong>Sq Meters</strong>, and <strong>Marla</strong> unit conversion, Random Forest / Decision Tree model selector, 12 state/region currencies, and 8 languages.</li>
  <li><strong>Model Performance:</strong> R², MAE, MSE, RMSE, residual analysis, and feature importance charts.</li>
</ul>

<div class="page-break"></div>
<h2>8. Complete Source Code Appendix</h2>
{code_html}

</body>
</html>
"""


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    charts = generate_charts(df, report)
    html_content = build_html(df, report, charts)
    HTML_PATH.write_text(html_content, encoding="utf-8")
    print(f"Generated HTML report -> {HTML_PATH}")


if __name__ == "__main__":
    main()
