# Automated Customer Segmentation Analysis Pipeline

A deployable Streamlit application that preprocesses customer data, evaluates cluster counts, applies K-means, visualizes segments with PCA, and generates marketing recommendations.

## Features

- Upload your own customer CSV or use the included sample dataset.
- Median imputation for missing numeric values.
- StandardScaler feature scaling.
- Elbow method and silhouette-score evaluation.
- K-means clustering with reproducible settings.
- PCA scatter plot for visual segment exploration.
- Cluster profiles and rule-based marketing suggestions.
- Download clustered customers as CSV and a Markdown summary report.

## 1. Requirements

- Python 3.10–3.12 recommended
- pip
- Git (for GitHub upload)

## 2. Run locally on Windows

Open Command Prompt in this project folder:

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser, usually at `http://localhost:8501`.

If `py` is not recognized, use `python` instead. If your computer has multiple Python versions, Python 3.12 is a safe choice for this project.

## 3. Dataset format

Upload a CSV with at least two numeric columns. The sample dataset uses:

- `CustomerID` — customer identifier (do not select it as a clustering feature)
- `Age`
- `AnnualIncome_k` — annual income in thousands
- `SpendingScore` — score from 1 to 100
- `PurchaseFrequency` — purchases in the measured period
- `DaysSinceLastPurchase`
- `WebsiteVisitsPerMonth`

For your own data, select meaningful numeric behavior features in the app. Avoid IDs, phone numbers, and other unique identifiers as model features.

## 4. Push to GitHub

Create a new empty repository on GitHub. In Command Prompt, from this folder:

```bash
git init
git add .
git commit -m "Build customer segmentation analysis pipeline"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/customer-segmentation-analysis.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. Do not upload private customer data or credentials.

## 5. Deploy free on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/ using GitHub.
2. Click **Create app**.
3. Select your repository, branch `main`, and main file path `app.py`.
4. Click **Deploy**.
5. Wait for dependency installation and app startup. Streamlit will provide a public app URL.

Keep `app.py`, `requirements.txt`, and the `data/` folder in the repository root structure as provided.

## 6. How to use

1. Open the app.
2. Use the sample data or upload your customer CSV.
3. Select numeric features for segmentation.
4. Compare the elbow and silhouette charts.
5. Choose a K value in the sidebar.
6. Review the PCA plot, cluster profiles, and marketing recommendations.
7. Download the clustered CSV and report.

## 7. Evaluation criteria mapping

| Evaluation criterion | Implementation |
|---|---|
| Code quality | Functions, clear names, organized workflow |
| Functionality | CSV loading, preprocessing, K-means, PCA, report |
| Accuracy | Elbow and silhouette evaluation, reproducible model |
| Efficiency | Vectorized pandas / scikit-learn operations |
| Communication | Cluster profiles and plain-language marketing actions |

## Important interpretation note

The included dataset is synthetic and intended for demonstration. For a real business, use consented, appropriately protected customer data and validate segment-level campaign ideas with controlled experiments. K-means results depend on selected features, scaling, and K.
