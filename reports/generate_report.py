"""Generate HomiQ L&T EduTech End-Term Assessment HTML and charts."""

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
HTML_PATH = OUT_DIR / "HomiQ_Report.html"


def encode_image_b64(img_path: Path) -> str:
    return base64.b64encode(img_path.read_bytes()).decode("ascii")


def generate_charts(df: pd.DataFrame, report: dict) -> dict[str, Path]:
    """Generate high-resolution (300 DPI) EDA and evaluation charts."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    charts: dict[str, Path] = {}

    # 1. Price distribution
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=300)
    sns.histplot(df["SalePrice"], bins=40, kde=True, color="#9A3412", ax=ax)
    ax.axvline(
        df["SalePrice"].median(),
        color="#1E3A8A",
        linestyle="--",
        linewidth=1.8,
        label=f"Median: ${df['SalePrice'].median():,.0f}",
    )
    ax.set_title("Distribution of House Sale Prices (Ames Housing)", fontweight="bold")
    ax.set_xlabel("SalePrice (USD)")
    ax.set_ylabel("Number of Houses")
    ax.legend(frameon=True)
    plt.tight_layout()
    p1 = CHARTS_DIR / "01_price_distribution.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    charts["price_dist"] = p1

    # 2. Living Area vs SalePrice
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=300)
    sns.scatterplot(data=df, x="GrLivArea", y="SalePrice", hue="OverallQual", palette="YlOrRd", alpha=0.75, ax=ax)
    ax.set_title("Above-Ground Living Area (GrLivArea) vs SalePrice", fontweight="bold")
    ax.set_xlabel("Living Area (sq ft)")
    ax.set_ylabel("SalePrice (USD)")
    plt.tight_layout()
    p2 = CHARTS_DIR / "02_living_area_vs_price.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    charts["area_scatter"] = p2

    # 3. Correlation Heatmap
    core_cols = [
        "SalePrice", "OverallQual", "GrLivArea", "GarageCars",
        "TotalBsmtSF", "FullBath", "YearBuilt", "YearRemodAdd", "LotArea", "BedroomAbvGr",
    ]
    fig, ax = plt.subplots(figsize=(9, 6.2), dpi=300)
    sns.heatmap(
        df[core_cols].corr(numeric_only=True),
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (Ames Housing)", fontweight="bold", pad=12)
    plt.tight_layout()
    p3 = CHARTS_DIR / "03_correlation_heatmap.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    charts["corr_heatmap"] = p3

    # 4. Neighborhood Average Prices
    neigh_avg = df.groupby("Neighborhood")["SalePrice"].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.8), dpi=300)
    neigh_avg.plot(kind="barh", color="#C2410C", ax=ax)
    ax.set_title("Average House SalePrice by Neighborhood", fontweight="bold")
    ax.set_xlabel("Average SalePrice (USD)")
    ax.set_ylabel("Neighborhood")
    plt.tight_layout()
    p4 = CHARTS_DIR / "04_neighborhood_prices.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    charts["neighborhood"] = p4

    # 5. Bedrooms & Bathrooms Boxplots
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300)
    sns.boxplot(data=df, x="BedroomAbvGr", y="SalePrice", color="#E06D53", ax=axes[0])
    axes[0].set_title("Bedrooms vs SalePrice", fontweight="bold")
    axes[0].set_xlabel("Bedrooms Above Grade")
    axes[0].set_ylabel("SalePrice (USD)")
    sns.boxplot(data=df, x="FullBath", y="SalePrice", color="#9A3412", ax=axes[1])
    axes[1].set_title("Full Bathrooms vs SalePrice", fontweight="bold")
    axes[1].set_xlabel("Full Bathrooms")
    axes[1].set_ylabel("SalePrice (USD)")
    plt.tight_layout()
    p5 = CHARTS_DIR / "05_bedrooms_bathrooms.png"
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    charts["bed_bath"] = p5

    # 6. Actual vs Predicted
    actual = np.array(report["test_predictions"]["actual"])
    predicted = np.array(report["test_predictions"]["predicted"])
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=300)
    ax.scatter(actual, predicted, alpha=0.72, color="#1E3A8A", edgecolors="white", linewidth=0.5, s=48)
    lims = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    ax.plot(lims, lims, linestyle="--", color="#DC2626", linewidth=1.8, label="Ideal Fit (y = x)")
    ax.set_title("Actual vs. Predicted House Sale Prices (Test Set)", fontweight="bold")
    ax.set_xlabel("Actual SalePrice (USD)")
    ax.set_ylabel("Predicted SalePrice (USD)")
    ax.legend(frameon=True)
    plt.tight_layout()
    p6 = CHARTS_DIR / "06_actual_vs_predicted.png"
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    charts["actual_vs_pred"] = p6

    # 7. Feature Importance
    imp_df = pd.DataFrame(report["feature_importance"]).head(10).sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=300)
    ax.barh(imp_df["Feature"], imp_df["Importance"], color="#9A3412")
    ax.set_title("Top 10 Feature Importances (DecisionTreeRegressor)", fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    p7 = CHARTS_DIR / "07_feature_importance.png"
    fig.savefig(p7, dpi=300)
    plt.close(fig)
    charts["feat_imp"] = p7

    # 8. Model Comparison
    comp_df = pd.DataFrame(report["model_comparison"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), dpi=300)
    sns.barplot(
        data=comp_df, x="Model", y="r2", hue="Model",
        palette=["#9A3412", "#64748B", "#0F766E"], legend=False, ax=axes[0]
    )
    axes[0].set_title("R² Score Comparison (Higher is Better)", fontweight="bold")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("R² Score")
    axes[0].tick_params(axis="x", rotation=12)

    sns.barplot(
        data=comp_df, x="Model", y="rmse", hue="Model",
        palette=["#9A3412", "#64748B", "#0F766E"], legend=False, ax=axes[1]
    )
    axes[1].set_title("RMSE Comparison in USD (Lower is Better)", fontweight="bold")
    axes[1].set_ylabel("RMSE (USD)")
    axes[1].tick_params(axis="x", rotation=12)
    plt.tight_layout()
    p8 = CHARTS_DIR / "08_model_comparison.png"
    fig.savefig(p8, dpi=300)
    plt.close(fig)
    charts["model_comp"] = p8

    # Live deployment screenshots if captured
    shot1 = CHARTS_DIR / "09_app_home.png"
    shot2 = CHARTS_DIR / "10_app_predict_section.png"
    if shot1.exists():
        charts["app_home"] = shot1
    if shot2.exists():
        charts["app_predict"] = shot2

    return charts


def read_code(rel_path: str) -> str:
    return html.escape((BASE_DIR / rel_path).read_text(encoding="utf-8"))


def build_html(df: pd.DataFrame, report: dict, charts: dict[str, Path]) -> str:
    pm = report["primary_metrics"]
    cs = report["cleaning_stats"]
    sp = report["split_info"]
    bp = report["best_params"]

    rf_row = next((r for r in report["model_comparison"] if "Random Forest" in r["Model"]), None)
    lr_row = next((r for r in report["model_comparison"] if "Linear Regression" in r["Model"]), None)

    comp_rows = "".join(
        f"<tr><td>{r['Model']}</td><td>{r['r2']:.4f}</td><td>${r['mae']:,.2f}</td><td>₹{r['mae'] * 84.5:,.0f}</td><td>{r['mse']:,.0f}</td><td>${r['rmse']:,.2f}</td></tr>"
        for r in report["model_comparison"]
    )

    screenshots_html = ""
    if "app_home" in charts:
        screenshots_html += f"""
        <div class="chart-box">
          <img src="data:image/png;base64,{encode_image_b64(charts['app_home'])}" alt="HomiQ Home Dashboard">
          <div class="figure-caption">Figure 9: Live deployment screenshot of HomiQ's Home Dashboard with top navigation bar, Region/Currency &amp; Language selectors, and Market Pulse.</div>
        </div>
        """
    if "app_predict" in charts:
        screenshots_html += f"""
        <div class="chart-box">
          <img src="data:image/png;base64,{encode_image_b64(charts['app_predict'])}" alt="HomiQ Predict House Price">
          <div class="figure-caption">Figure 10: Live deployment screenshot of HomiQ's State/Language Directory and 12-feature House Price Predictor (Gaj unit &amp; Random Forest / Decision Tree selector).</div>
        </div>
        """

    code_sections = [
        ("10.1 Dependencies (<code>requirements.txt</code>)", read_code("requirements.txt")),
        ("10.2 Theme Configuration (<code>.streamlit/config.toml</code>)", read_code(".streamlit/config.toml")),
        ("10.3 Data Inspection &amp; Preprocessing Pipeline (<code>src/preprocessing.py</code>)", read_code("src/preprocessing.py")),
        ("10.4 Model Training &amp; GridSearchCV (<code>src/model_training.py</code>)", read_code("src/model_training.py")),
        ("10.5 Evaluation Utilities (<code>src/evaluation.py</code>)", read_code("src/evaluation.py")),
        ("10.6 Multi-State Currency &amp; Language Module (<code>src/i18n.py</code>)", read_code("src/i18n.py")),
        ("10.7 Offline Training Entry Point (<code>train.py</code>)", read_code("train.py")),
        ("10.8 Interactive Web Application (<code>app.py</code>)", read_code("app.py")),
    ]
    code_html = "".join(
        f"<h3>{title}</h3><pre><code>{content}</code></pre>"
        for title, content in code_sections
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>HomiQ — End Term Assessment Report (L&amp;T EduTech)</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 20mm 16mm;
    @bottom-left {{
      content: "HomiQ — Smart Real-Estate Price Prediction";
      font-family: 'Segoe UI', Arial, sans-serif;
      font-size: 8.5pt;
      color: #64748b;
      border-top: 1px solid #cbd5e1;
      padding-top: 4px;
      white-space: nowrap;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'Segoe UI', Arial, sans-serif;
      font-size: 8.5pt;
      color: #64748b;
      border-top: 1px solid #cbd5e1;
      padding-top: 4px;
      white-space: nowrap;
    }}
  }}
  body {{
    font-family: 'Segoe UI', Calibri, Arial, sans-serif;
    color: #1e293b;
    line-height: 1.55;
    font-size: 10pt;
    margin: 0;
  }}
  .top-bar {{
    border-top: 3.5px solid #1e3a8a;
    padding-top: 8px;
    margin-bottom: 10px;
  }}
  .kicker {{
    font-size: 8.5pt;
    font-weight: 700;
    color: #1e3a8a;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }}
  .doc-title {{
    font-size: 22pt;
    font-weight: 800;
    color: #0f172a;
    margin: 6px 0 4px 0;
    line-height: 1.2;
  }}
  .doc-title span {{
    font-size: 16pt;
    font-weight: 700;
  }}
  .doc-subtitle {{
    color: #475569;
    font-size: 10.5pt;
    margin: 0 0 16px 0;
  }}
  h2 {{
    color: #1e3a8a;
    font-size: 13pt;
    border-bottom: 1.5px solid #cbd5e1;
    padding-bottom: 4px;
    margin-top: 18px;
    margin-bottom: 8px;
    page-break-after: avoid;
  }}
  h3 {{
    color: #0f172a;
    font-size: 11pt;
    margin-top: 12px;
    margin-bottom: 6px;
    page-break-after: avoid;
  }}
  p {{ margin: 6px 0 10px 0; }}
  ul, ol {{ margin: 6px 0 10px 18px; padding-left: 10px; }}
  li {{ margin-bottom: 5px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 9pt;
    page-break-inside: auto;
  }}
  thead {{ display: table-header-group; }}
  tr {{ page-break-inside: avoid; }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 7px 10px;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #1e3a8a;
    color: #ffffff;
    font-weight: 700;
  }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  .formula-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 10px 14px;
    text-align: center;
    font-family: 'Cambria Math', 'Times New Roman', serif;
    font-size: 10.5pt;
    margin: 10px 0;
    page-break-inside: avoid;
  }}
  .callout-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #1e3a8a;
    border-radius: 4px;
    padding: 10px 14px;
    margin: 12px 0;
    font-size: 9.5pt;
    page-break-inside: avoid;
  }}
  .chart-box {{
    margin: 12px 0 14px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .chart-box img {{
    max-width: 96%;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
  }}
  .figure-caption {{
    font-size: 8.8pt;
    font-style: italic;
    color: #475569;
    margin-top: 5px;
    text-align: center;
  }}
  code {{
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    font-family: Consolas, 'Courier New', monospace;
    font-size: 8.8pt;
  }}
  pre {{
    background: #0f172a;
    color: #e2e8f0;
    padding: 10px 12px;
    border-radius: 6px;
    font-size: 7.4pt;
    line-height: 1.35;
    white-space: pre-wrap;
    word-break: break-word;
    margin: 6px 0 14px 0;
  }}
  pre code {{
    background: transparent;
    padding: 0;
    color: inherit;
    font-size: inherit;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="top-bar">
  <div class="kicker">L&amp;T EDUTECH &bull; END TERM ASSESSMENT REPORT</div>
  <div class="doc-title">HomiQ: <span>Predicting House Prices Based on Features Using Machine Learning</span></div>
  <div class="doc-subtitle">Data Science For Business &bull; Decision Tree Regression &amp; Streamlit Deployment</div>
</div>

<table>
  <thead>
    <tr><th style="width: 28%;">Project Attribute</th><th>Details</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Course Title</strong></td><td>Data Science For Business</td></tr>
    <tr><td><strong>Project Title</strong></td><td>Predicting House Prices Based on Features Using Machine Learning (<strong>HomiQ</strong>)</td></tr>
    <tr><td><strong>Group / Team</strong></td><td>Anamika Tanwar<br>Ashutosh Bhandari<br>Shivesh Maurya<br>Kriday Singh</td></tr>
    <tr><td><strong>Dataset</strong></td><td>Ames Housing Dataset (Kaggle, 1,460 records, 81 columns)</td></tr>
    <tr><td><strong>Primary Algorithm</strong></td><td>Decision Tree Regression (<code>DecisionTreeRegressor</code> + 5-Fold <code>GridSearchCV</code>) &amp; Random Forest Benchmark</td></tr>
  </tbody>
</table>

<h2>1. Executive Summary &amp; Problem Statement</h2>
<p>
  Residential real estate pricing depends on dozens of interacting factors—including living area, plot size, room count,
  structural quality, age, renovation history, and neighborhood location. Traditional manual appraisals are slow,
  expensive, and prone to subjective bias, leaving homebuyers, sellers, and analysts without rapid, transparent pricing benchmarks.
</p>
<p>
  The objective of <strong>HomiQ</strong> is to design, evaluate, and deploy an end-to-end supervised Machine Learning
  solution that estimates residential property prices (<code>SalePrice</code>) using <strong>Decision Tree Regression</strong>
  (benchmarked against Linear Regression and Random Forest) and delivers instant, accessible valuations through a deployed web platform:
</p>
<ul>
  <li><strong>Multi-Unit &amp; Multi-Currency Accessibility:</strong> Supports real-time area conversion across <em>Gaj (Square Yard)</em>, <em>Sq Ft</em>, <em>Sq Meters</em>, and <em>Marla</em>, along with 12 state/global currencies (including Indian States in INR ₹) and 8 languages.</li>
  <li><strong>Reliable Input Validation &amp; Dual-Model Choice:</strong> Enforces zero-data input validation and lets users choose between the primary tuned <code>DecisionTreeRegressor</code> and a high-accuracy <code>RandomForestRegressor</code> (R² = 0.8827).</li>
  <li><strong>Explainable Market Benchmarking:</strong> Compares every predicted price against the selected neighborhood's average and overall market average, showing estimated confidence ranges (± Test MAE) and per-unit rates.</li>
</ul>

<h2>2. System Architecture &amp; Technology Stack</h2>
<p>
  <strong>HomiQ</strong> uses a decoupled, two-phase architecture that separates offline model training and hyperparameter
  tuning from real-time web inference, ensuring instant predictions without retraining on every request:
</p>
<ul>
  <li><strong>Phase 1 — Offline Training &amp; Artifact Pipeline (<code>train.py</code>):</strong> Performs data ingestion, deduplication, outlier removal, <code>ColumnTransformer</code> preprocessing, 80:20 train-test splitting, 5-fold <code>GridSearchCV</code> tuning, evaluation, and serialization of fitted pipelines (<code>house_price_model.pkl</code>, <code>rf_model.pkl</code>) and metrics (<code>evaluation_report.json</code>).</li>
  <li><strong>Phase 2 — Live Interactive Web Application (<code>app.py</code>):</strong> Caches the dataset and persisted Joblib pipelines in memory using <code>@st.cache_data</code> and <code>@st.cache_resource</code>, serving instant predictions, interactive Plotly EDA, and one-click PDF report downloads.</li>
</ul>

<table>
  <thead>
    <tr><th style="width: 22%;">Layer</th><th style="width: 26%;">Technology / Library</th><th>Role in HomiQ</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Programming Language</strong></td><td>Python 3.13+</td><td>Core runtime for preprocessing, ML modeling, reporting, and deployment</td></tr>
    <tr><td><strong>Data Engineering</strong></td><td>Pandas, NumPy</td><td>CSV loading, missing-value auditing, outlier filtering, and feature transforms</td></tr>
    <tr><td><strong>Machine Learning</strong></td><td>Scikit-learn, Joblib</td><td><code>ColumnTransformer</code>, <code>SimpleImputer</code>, <code>OneHotEncoder</code>, <code>DecisionTreeRegressor</code>, <code>GridSearchCV</code>, <code>RandomForestRegressor</code>, serialization</td></tr>
    <tr><td><strong>Visualization</strong></td><td>Plotly, Matplotlib, Seaborn</td><td>Interactive web charts and 300 DPI static publication figures</td></tr>
    <tr><td><strong>Web Deployment</strong></td><td>Streamlit</td><td>Multi-page dashboard with top navbar, state/currency &amp; language selectors, and PDF export</td></tr>
  </tbody>
</table>

<h2>3. Step 1: Data Collection &amp; Feature Schema</h2>
<p>
  The project uses the real-world <strong>Ames Housing Dataset</strong> (<code>data/housing.csv</code>, sourced from Kaggle's
  <em>House Prices: Advanced Regression Techniques</em>), containing <strong>{len(df):,}</strong> verified property sales and
  <strong>{df.shape[1]}</strong> columns. The target variable is <code>SalePrice</code> (USD), ranging from
  <strong>${df['SalePrice'].min():,.0f}</strong> to <strong>${df['SalePrice'].max():,.0f}</strong> with a median of
  <strong>${df['SalePrice'].median():,.0f}</strong>. Twelve core predictors covering size, layout, quality, age, and location were selected:
</p>

<table>
  <thead>
    <tr><th style="width: 18%;">Feature Name</th><th style="width: 16%;">Data Type</th><th style="width: 18%;">Range / Values</th><th>Description &amp; Analytical Relevance</th></tr>
  </thead>
  <tbody>
    <tr><td><code>GrLivArea</code></td><td>Numeric (int)</td><td>334 – 5,642 sq ft</td><td>Above-ground living area; one of the strongest linear drivers of price</td></tr>
    <tr><td><code>LotArea</code></td><td>Numeric (int)</td><td>1,300 – 215,245 sq ft</td><td>Total plot / lot size; captures land value alongside interior area</td></tr>
    <tr><td><code>BedroomAbvGr</code></td><td>Numeric (int)</td><td>0 – 8</td><td>Bedrooms above grade; reflects family capacity and layout tier</td></tr>
    <tr><td><code>FullBath</code></td><td>Numeric (int)</td><td>0 – 3</td><td>Full bathrooms above grade; strongly differentiates mid vs. luxury homes</td></tr>
    <tr><td><code>YearBuilt</code></td><td>Numeric (int)</td><td>1872 – 2010</td><td>Original construction year; captures structural age and modern standards</td></tr>
    <tr><td><code>YearRemodAdd</code></td><td>Numeric (int)</td><td>1950 – 2010</td><td>Year of latest remodel/renovation; captures modernized value</td></tr>
    <tr><td><code>GarageCars</code></td><td>Numeric (int)</td><td>0 – 4 cars</td><td>Garage capacity in cars; strong indicator of suburban property tier</td></tr>
    <tr><td><code>OverallQual</code></td><td>Ordinal (1–10)</td><td>1 – 10</td><td>Overall material and finish quality; highest correlation with <code>SalePrice</code> (r = 0.79)</td></tr>
    <tr><td><code>OverallCond</code></td><td>Ordinal (1–10)</td><td>1 – 9</td><td>Overall maintenance and condition rating of the dwelling</td></tr>
    <tr><td><code>TotalBsmtSF</code></td><td>Numeric (int)</td><td>0 – 6,110 sq ft</td><td>Total basement square footage; adds significant usable space value</td></tr>
    <tr><td><code>Neighborhood</code></td><td>Categorical (25)</td><td>Ames districts</td><td>Physical district within Ames; captures sharp location-based price tiers</td></tr>
    <tr><td><code>HouseStyle</code></td><td>Categorical (8)</td><td>1Story, 2Story, etc.</td><td>Number of stories and architectural dwelling style</td></tr>
    <tr><td><code>SalePrice</code> (Target)</td><td>Numeric (int)</td><td>$34,900 – $755,000</td><td>Actual property sale price in USD (converted dynamically to regional currencies in UI)</td></tr>
  </tbody>
</table>

<h2>4. Step 2: Data Preprocessing</h2>
<p>
  Before training, the raw dataset (1,460 rows, 7,829 missing cells across 81 columns) passes through a reproducible
  Scikit-learn preprocessing pipeline in <code>src/preprocessing.py</code>:
</p>
<ul>
  <li><strong>Deduplication &amp; Target Integrity:</strong> Verified 0 duplicate records and 0 missing <code>SalePrice</code> entries.</li>
  <li><strong>Outlier Handling:</strong> Removed <strong>{cs['outliers_removed']}</strong> well-known Ames partial-sale anomalies (<code>GrLivArea &gt; 4,000</code> sq ft sold for <code>&lt; $300,000</code>), leaving <strong>{cs['final_rows']:,}</strong> clean records.</li>
  <li><strong>ColumnTransformer Imputation &amp; Encoding:</strong> Numeric features are imputed using <code>SimpleImputer(strategy="median")</code>; categorical features (<code>Neighborhood</code>, <code>HouseStyle</code>) use <code>SimpleImputer(strategy="most_frequent")</code> followed by <code>OneHotEncoder(handle_unknown="ignore", sparse_output=False)</code>.</li>
  <li><strong>Train-Test Split:</strong> Reproducible 80:20 partition (<code>random_state=42</code>) creating <strong>{sp['train_rows']:,}</strong> training rows and <strong>{sp['test_rows']:,}</strong> unseen test rows.</li>
</ul>

<h2>5. Step 3: Exploratory Data Analysis (EDA)</h2>
<p>
  Visual exploration confirmed key distributional properties, feature correlations, and location effects prior to modeling:
</p>
<ul>
  <li><strong>Right-Skewed Price Distribution:</strong> Most homes trade between $129,975 (25th percentile) and $214,000 (75th percentile), with a long luxury tail up to $755,000.</li>
  <li><strong>Quality &amp; Size Dominance:</strong> Pearson correlation shows <code>OverallQual</code> (0.79), <code>GrLivArea</code> (0.71), <code>GarageCars</code> (0.64), and <code>TotalBsmtSF</code> (0.61) have the strongest positive linear links with <code>SalePrice</code>.</li>
  <li><strong>Location Stratification:</strong> Premium neighborhoods such as <code>NoRidge</code>, <code>NridgHt</code>, and <code>StoneBr</code> average over $300,000, more than triple entry-level districts like <code>MeadowV</code> and <code>IDOTRR</code>.</li>
</ul>

<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['price_dist'])}" alt="SalePrice Distribution">
  <div class="figure-caption">Figure 1: Distribution of SalePrice showing right skewness and the $163,000 market median.</div>
</div>

<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['area_scatter'])}" alt="Living Area vs SalePrice">
  <div class="figure-caption">Figure 2: Above-ground living area (GrLivArea) vs. SalePrice colored by OverallQual (1–10).</div>
</div>

<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['corr_heatmap'])}" alt="Correlation Heatmap">
  <div class="figure-caption">Figure 3: Pearson correlation heatmap across the 10 core numerical features and SalePrice.</div>
</div>

<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['neighborhood'])}" alt="Neighborhood Prices">
  <div class="figure-caption">Figure 4: Average property sale price across all 25 Ames neighborhoods.</div>
</div>

<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['bed_bath'])}" alt="Bedrooms and Bathrooms vs SalePrice">
  <div class="figure-caption">Figure 5: SalePrice distributions across bedroom and full-bathroom tiers.</div>
</div>

<h2>6. Step 4: Model Building (Decision Tree Regression)</h2>
<p>
  To satisfy the regression task requirement while keeping decision logic interpretable, we wrapped the
  <code>ColumnTransformer</code> and <code>DecisionTreeRegressor(random_state=42)</code> inside a unified Scikit-learn
  <code>Pipeline</code>. A Decision Tree partitions the feature space into axis-aligned regions <em>R<sub>m</sub></em> by
  minimizing squared error impurity at each split, predicting the mean target value of training samples in the terminal leaf:
</p>
<div class="formula-box">
  &#375;(x) = &Sigma;<sub>m=1..M</sub> c<sub>m</sub> &middot; I(x &isin; R<sub>m</sub>), &nbsp;&nbsp; where c<sub>m</sub> = (1 / |R<sub>m</sub>|) &Sigma;<sub>x<sub>i</sub> &isin; R<sub>m</sub></sub> y<sub>i</sub>
</div>
<p>
  We tuned hyperparameters via <strong>5-Fold <code>GridSearchCV</code></strong> (scoring = R²) across <code>max_depth</code>,
  <code>min_samples_split</code>, <code>min_samples_leaf</code>, and <code>criterion</code>. The best cross-validated
  configuration was: <strong><code>criterion="{bp['criterion']}"</code>, <code>max_depth={bp['max_depth']}</code>,
  <code>min_samples_split={bp['min_samples_split']}</code>, <code>min_samples_leaf={bp['min_samples_leaf']}</code></strong>
  (Best 5-Fold CV R² = <strong>{report['cv_r2']:.4f}</strong>). We also trained <code>LinearRegression</code> and
  <code>RandomForestRegressor</code> (200 trees) on the identical split for rigorous benchmarking.
</p>

<h2>7. Step 5: Model Evaluation &amp; Statistical Intuition</h2>
<p>
  All models were evaluated strictly on the held-out 20% test set (<strong>{sp['test_rows']}</strong> unseen properties)
  using standard regression metrics:
</p>
<ul>
  <li><strong>R² (Coefficient of Determination):</strong> Proportion of variance in house prices explained by the model (1.0 = perfect fit).</li>
  <li><strong>MAE (Mean Absolute Error):</strong> Average absolute dollar/rupee prediction error, directly interpretable in currency units.</li>
  <li><strong>MSE (Mean Squared Error):</strong> Average squared error; penalizes large mispredictions heavily during tree splitting.</li>
  <li><strong>RMSE (Root Mean Squared Error):</strong> Square root of MSE, expressed in currency units and sensitive to large outlier errors.</li>
</ul>

<div class="callout-box">
  <strong>Architectural Note on Decision Tree Step Behavior:</strong> Because <code>DecisionTreeRegressor</code> predicts the
  mean of at least <code>min_samples_leaf={bp['min_samples_leaf']}</code> training homes per leaf, its lowest terminal leaf
  averages <strong>$60,985.71</strong> (~₹51.53 L) and predictions move in discrete steps across split thresholds. To give
  users smoother price sensitivity while retaining Decision Tree as the primary project model, <strong>HomiQ</strong>
  additionally exposes the benchmarked <code>RandomForestRegressor</code> (R² = 0.8827) in the predictor UI.
</div>

<h3>7.1 Quantitative Performance Summary (Test Set: 292 Properties)</h3>
<table>
  <thead>
    <tr><th>Model</th><th>R² Score</th><th>MAE (USD)</th><th>MAE (INR ₹)</th><th>MSE (USD²)</th><th>RMSE (USD)</th></tr>
  </thead>
  <tbody>{comp_rows}</tbody>
</table>

<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['actual_vs_pred'])}" alt="Actual vs Predicted">
  <div class="figure-caption">Figure 6: Actual vs. Predicted SalePrice on the test set with ideal-fit diagonal reference line (y = x).</div>
</div>

<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['feat_imp'])}" alt="Feature Importance">
  <div class="figure-caption">Figure 7: Top 10 feature importances learned by the tuned DecisionTreeRegressor.</div>
</div>

<div class="chart-box">
  <img src="data:image/png;base64,{encode_image_b64(charts['model_comp'])}" alt="Model Comparison">
  <div class="figure-caption">Figure 8: Side-by-side R² and RMSE benchmark comparing Decision Tree, Linear Regression, and Random Forest.</div>
</div>

<h2>8. Step 6: Deployment — HomiQ Web Application</h2>
<p>
  To make the trained pipeline accessible to end users, the system is deployed as <strong>HomiQ</strong>—a dark
  espresso-brown and terracotta-red <strong>Streamlit</strong> web application organized around a full-width top navigation
  bar and independent <strong>State / Region &amp; Currency</strong> and <strong>Language</strong> controls:
</p>
<ul>
  <li><strong>8.1 Top Navigation, Currency &amp; Localization Bar:</strong> Provides instant switching across 5 views (<em>Home</em>, <em>Explore Data</em>, <em>Predict Price</em>, <em>Performance</em>, <em>About</em>), 12 regional currencies (7 Indian states in INR ₹ + USA, UK, EU, UAE, Japan), and 8 languages without cross-reset glitches.</li>
  <li><strong>8.2 Expanded Front-Page Dashboard:</strong> Features a Hero CTA card, live <em>Market Pulse</em> Bento summary, KPI cards, one-click <em>Download Report (PDF)</em> button, State/Language directory, and expandable previews of Predict, Explore, Performance, and About.</li>
  <li><strong>8.3 Interactive House Price Predictor:</strong> Uses 12 slider/dropdown inputs (with zero <code>-</code>/<code>+</code> steppers), supports <strong>Gaj</strong>, <strong>Sq Ft</strong>, <strong>Sq Meters</strong>, and <strong>Marla</strong> unit conversion, enforces strict zero-data input validation, and outputs the estimated price, ±MAE range, rate per unit, and neighborhood comparison chart.</li>
  <li><strong>8.4 Explore Data &amp; Model Performance Tabs:</strong> Present human-readable property tables (plus raw 81-column toggle), missing-value diagnostics, 7 interactive Plotly EDA charts, and residual/feature-importance diagnostics.</li>
</ul>

{screenshots_html}

<h2>9. Key Insights, Limitations &amp; Recommendations</h2>
<h3>9.1 Key Analytical Insights</h3>
<ul>
  <li><strong>Build Quality &amp; Living Space Lead Valuation:</strong> <code>OverallQual</code> (~65% Decision Tree importance, r = 0.79) and <code>GrLivArea</code> (r = 0.71) drive the majority of price separation, followed by <code>TotalBsmtSF</code> and <code>YearBuilt</code>.</li>
  <li><strong>Ensemble Advantage Over Single Trees:</strong> While a single tuned Decision Tree achieves R² = {pm['r2']:.4f} (MAE = ${pm['mae']:,.2f}), averaging 200 trees in Random Forest improves Test R² to <strong>{rf_row['r2']:.4f}</strong> and lowers MAE to <strong>${rf_row['mae']:,.2f}</strong>.</li>
  <li><strong>Localized Units Improve Usability:</strong> Supporting regional land units (<em>Gaj</em>, <em>Marla</em>) and INR Lakhs/Crores formatting bridges global housing datasets with Indian real-estate workflows.</li>
</ul>

<h3>9.2 Methodological &amp; Data Limitations</h3>
<ul>
  <li><strong>Geographic Baseline &amp; Currency Scaling:</strong> Underlying property records come from Ames, Iowa (USD). Regional currency views apply fixed exchange multipliers rather than local Indian municipal circle rates.</li>
  <li><strong>Step-Function Extrapolation Limit:</strong> A single Decision Tree cannot extrapolate outside the range of its training leaves, creating a floor at ${60985.71:,.2f} (~₹51.53 L) when <code>min_samples_leaf=4</code>.</li>
  <li><strong>Unobserved Factors:</strong> Micro-location factors such as road width, metro proximity, legal title status, and school ratings are not recorded in the tabular dataset.</li>
</ul>

<h3>9.3 Strategic Recommendations &amp; Future Scope</h3>
<ul>
  <li><strong>Regional Dataset Fine-Tuning:</strong> Retrain the pipeline on city-specific Indian housing listings (e.g., Delhi NCR, Mumbai, Bengaluru) to calibrate native INR pricing per Gaj/Sq Ft.</li>
  <li><strong>Log-Target &amp; Gradient Boosting:</strong> Apply <code>TransformedTargetRegressor(func=np.log1p)</code> and benchmark XGBoost / LightGBM to reduce high-value tail errors.</li>
  <li><strong>Cloud Deployment:</strong> Deploy the GitHub repository (<code>ashubhandari22/house-price-prediction</code>) on Streamlit Community Cloud for 24/7 public access.</li>
</ul>

<div class="page-break"></div>
<h2>10. Complete Source Code Appendix</h2>
<p>
  The complete modular Python source code, Streamlit theme configuration, and dependency specification for
  <strong>HomiQ</strong> are provided below:
</p>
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
    print(f"Generated HomiQ HTML report -> {HTML_PATH}")


if __name__ == "__main__":
    main()
