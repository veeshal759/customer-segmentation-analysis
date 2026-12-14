import io
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="wide")

FEATURES_DEFAULT = [
    "Age", "AnnualIncome_k", "SpendingScore",
    "PurchaseFrequency", "DaysSinceLastPurchase",
    "WebsiteVisitsPerMonth"
]

st.title("🛍️ Automated Customer Segmentation")
st.caption("Discover customer groups, understand purchase behavior, and turn insights into marketing actions.")

@st.cache_data
def load_sample():
    return pd.read_csv("data/sample_customers.csv")

def marketing_recommendation(profile, overall):
    spend = profile.get("SpendingScore", overall.get("SpendingScore", 0))
    freq = profile.get("PurchaseFrequency", overall.get("PurchaseFrequency", 0))
    recency = profile.get("DaysSinceLastPurchase", overall.get("DaysSinceLastPurchase", 0))
    income = profile.get("AnnualIncome_k", overall.get("AnnualIncome_k", 0))
    if spend >= overall.get("SpendingScore", 50) and freq >= overall.get("PurchaseFrequency", 5):
        return "Reward with loyalty benefits, VIP access, early product launches, and personalized bundles."
    if recency > overall.get("DaysSinceLastPurchase", 30) * 1.25:
        return "Run a win-back campaign: personalized discounts, reminders, and limited-time offers."
    if income >= overall.get("AnnualIncome_k", 50) and spend < overall.get("SpendingScore", 50):
        return "Promote premium products with tailored recommendations, demonstrations, and value messaging."
    if spend >= overall.get("SpendingScore", 50):
        return "Use cross-sell and upsell campaigns, product recommendations, and referral incentives."
    if freq <= overall.get("PurchaseFrequency", 5):
        return "Increase engagement through welcome journeys, first-repeat-purchase offers, and useful content."
    return "Test targeted offers and product recommendations; monitor response before increasing campaign spend."

with st.sidebar:
    st.header("⚙️ Project controls")
    uploaded = st.file_uploader("Upload customer CSV (optional)", type=["csv"])
    st.write("If no file is uploaded, the included sample dataset is used.")
    st.divider()
    st.subheader("Clustering settings")
    max_k = st.slider("Maximum clusters to evaluate", 3, 10, 8)
    chosen_k = st.slider("Number of clusters (K)", 2, 10, 5)
    st.caption("Choose K after reviewing the elbow and silhouette charts.")

try:
    raw = pd.read_csv(uploaded) if uploaded is not None else load_sample()
    duplicate_count = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().reset_index(drop=True)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

if raw.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

st.subheader("1. Dataset preview")
st.write(f"Rows: **{raw.shape[0]:,}** · Columns: **{raw.shape[1]}**")
st.dataframe(raw.head(12), use_container_width=True)

numeric_cols = raw.select_dtypes(include=np.number).columns.tolist()
if len(numeric_cols) < 2:
    st.error("Please upload a dataset with at least two numeric feature columns.")
    st.stop()

suggested = [c for c in FEATURES_DEFAULT if c in numeric_cols]
default_features = suggested if len(suggested) >= 2 else numeric_cols[:min(6, len(numeric_cols))]
features = st.multiselect("2. Select numeric features for segmentation", numeric_cols, default=default_features)

if len(features) < 2:
    st.warning("Select at least two numeric features to continue.")
    st.stop()

# Do not use likely identifier columns as model features unless explicitly selected.
X_raw = raw[features].copy()
missing_before = int(X_raw.isna().sum().sum())
imputer = SimpleImputer(strategy="median")
X_imputed = pd.DataFrame(imputer.fit_transform(X_raw), columns=features, index=raw.index)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

st.subheader("3. Data quality and preprocessing")
c1, c2, c3 = st.columns(3)
c1.metric("Missing feature values", f"{missing_before:,}")
c2.metric("Duplicate rows removed", f"{duplicate_count:,}")
c3.metric("Features selected", len(features))
st.success("Missing numeric values were filled with the median and selected features were standardized.")

# Evaluate candidate K values, ensuring there are enough rows.
n_samples = len(X_scaled)
k_values = list(range(2, min(max_k, n_samples - 1) + 1))
if len(k_values) < 2:
    st.error("The dataset needs at least four rows to compare cluster counts.")
    st.stop()

inertias, silhouettes = [], []
for k in k_values:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    inertias.append(float(model.inertia_))
    silhouettes.append(float(silhouette_score(X_scaled, labels)))

eval_df = pd.DataFrame({"K": k_values, "Inertia": inertias, "Silhouette Score": silhouettes})
best_sil_k = int(eval_df.loc[eval_df["Silhouette Score"].idxmax(), "K"])
chosen_k = min(chosen_k, n_samples - 1)

st.subheader("4. Find the number of clusters")
left, right = st.columns(2)
with left:
    fig_elbow = px.line(eval_df, x="K", y="Inertia", markers=True, title="Elbow method")
    fig_elbow.update_layout(xaxis_title="Number of clusters (K)", yaxis_title="Within-cluster sum of squares")
    st.plotly_chart(fig_elbow, use_container_width=True)
with right:
    fig_sil = px.line(eval_df, x="K", y="Silhouette Score", markers=True, title="Silhouette score")
    fig_sil.update_layout(xaxis_title="Number of clusters (K)", yaxis_title="Silhouette score")
    st.plotly_chart(fig_sil, use_container_width=True)

st.info(f"Highest silhouette score in the tested range: **K = {best_sil_k}**. Review the elbow curve and business context before finalizing K.")

# Final model
model = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
labels = model.fit_predict(X_scaled)
result = raw.copy()
result["Cluster"] = labels.astype(int)

st.subheader("5. Customer segments")
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)
plot_df = pd.DataFrame({"PCA 1": coords[:, 0], "PCA 2": coords[:, 1], "Cluster": labels.astype(str)})
if "CustomerID" in raw.columns:
    plot_df["CustomerID"] = raw["CustomerID"].astype(str)
fig_pca = px.scatter(
    plot_df, x="PCA 1", y="PCA 2", color="Cluster",
    hover_data=["CustomerID"] if "CustomerID" in plot_df.columns else None,
    title="Customer segments visualized with PCA"
)
fig_pca.update_traces(marker={"size": 8, "opacity": 0.75})
st.plotly_chart(fig_pca, use_container_width=True)
st.caption(f"The first two principal components explain {pca.explained_variance_ratio_.sum():.1%} of the variance in the selected features.")

# Summary and insights
st.subheader("6. Cluster profiles and marketing insights")
profile = result.groupby("Cluster")[features].mean().round(2)
profile.insert(0, "CustomerCount", result.groupby("Cluster").size())
st.dataframe(profile, use_container_width=True)

overall = X_imputed.mean().to_dict()
insight_rows = []
for cluster_id, row in profile.iterrows():
    rec = marketing_recommendation(row.to_dict(), overall)
    insight_rows.append({
        "Cluster": int(cluster_id),
        "Customers": int(row["CustomerCount"]),
        "Marketing recommendation": rec
    })
insights = pd.DataFrame(insight_rows)
for _, row in insights.iterrows():
    with st.expander(f"Cluster {row['Cluster']} · {row['Customers']} customers"):
        st.write(row["Marketing recommendation"])

st.subheader("7. Download results")
csv_bytes = result.to_csv(index=False).encode("utf-8")
report_lines = [
    "# Customer Segmentation Report",
    f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
    f"Customers analyzed: {len(result)}",
    f"Features used: {', '.join(features)}",
    f"Selected K: {chosen_k}",
    f"Best silhouette K in tested range: {best_sil_k}",
    f"Silhouette score for selected K: {silhouette_score(X_scaled, labels):.4f}",
    "",
    "## Cluster profiles",
    profile.to_string(),
    "",
    "## Marketing insights",
]
for _, row in insights.iterrows():
    report_lines.append(f"- Cluster {row['Cluster']} ({row['Customers']} customers): {row['Marketing recommendation']}")
report_text = "\n".join(report_lines)

c1, c2 = st.columns(2)
c1.download_button("⬇️ Download clustered customers (CSV)", csv_bytes, "customer_segments.csv", "text/csv", use_container_width=True)
c2.download_button("⬇️ Download summary report (Markdown)", report_text, "customer_segmentation_report.md", "text/markdown", use_container_width=True)

with st.expander("Methodology notes"):
    st.markdown("""
    - **Imputation:** Median imputation is robust to skewed numeric purchase data.
    - **Scaling:** StandardScaler prevents high-range variables from dominating distance calculations.
    - **K selection:** The elbow method examines diminishing inertia improvements; silhouette score measures separation and cohesion.
    - **K-means:** Random seed and `n_init=10` improve reproducibility and reduce sensitivity to initialization.
    - **PCA:** Two components provide a compact visual projection; they do not change the clustering model.
    - **Caution:** Clusters are exploratory groups, not proof of customer intent. Validate recommendations with campaign experiments.
    """)
