
# ============================================================
# DECODELABS - PROJECT 3
# UNSUPERVISED LEARNING: CUSTOMER SEGMENTATION
# Dataset: Customer Personality Analysis
# ============================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# ============================================================
# 1. PROJECT SETUP
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "marketing_campaign.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 65)
print("DECODELABS - CUSTOMER SEGMENTATION PROJECT")
print("=" * 65)

# ============================================================
# 2. DATA LOADING
# ============================================================

df = pd.read_csv(DATA_PATH, sep="\t")

print("\nDATASET LOADED SUCCESSFULLY")
print("Dataset Shape:", df.shape)

# ============================================================
# 3. DATA QUALITY ANALYSIS
# ============================================================

print("\nMISSING VALUES")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nDUPLICATES:", df.duplicated().sum())

print("\nDATA TYPES")
print(df.dtypes)

# ============================================================
# 4. DATA CLEANING
# ============================================================

data = df.copy()

# Convert customer registration date
data["Dt_Customer"] = pd.to_datetime(
    data["Dt_Customer"],
    format="%d-%m-%Y",
    errors="coerce"
)

# Handle missing income using median
income_median = data["Income"].median()

data["Income"] = data["Income"].fillna(income_median)

# Remove duplicate records if present
data = data.drop_duplicates()

print("\nDATA CLEANING COMPLETED")
print("Remaining missing values:", data.isnull().sum().sum())
print("Remaining duplicates:", data.duplicated().sum())

# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

# Calculate customer age using the latest year in dataset
reference_year = data["Dt_Customer"].dt.year.max()

data["Age"] = reference_year - data["Year_Birth"]

# Calculate customer tenure in days
latest_date = data["Dt_Customer"].max()

data["Customer_Tenure_Days"] = (
    latest_date - data["Dt_Customer"]
).dt.days

# Total spending across product categories
spending_columns = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds"
]

data["Total_Spending"] = data[spending_columns].sum(axis=1)

# Total purchases across different channels
purchase_columns = [
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases"
]

data["Total_Purchases"] = data[purchase_columns].sum(axis=1)

# Total children and teenagers at home
data["Family_Kids"] = data["Kidhome"] + data["Teenhome"]

# Total accepted marketing campaigns
campaign_columns = [
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
    "Response"
]

data["Total_Campaign_Accepted"] = data[campaign_columns].sum(axis=1)

print("\nFEATURE ENGINEERING COMPLETED")

print(data[
    ["Age", "Total_Spending",
     "Total_Purchases", "Family_Kids",
     "Customer_Tenure_Days",
     "Total_Campaign_Accepted"]
].head())

# ============================================================
# 6. OUTLIER TREATMENT
# ============================================================

# Use percentile capping instead of deleting customers
# This retains records while reducing extreme-value influence.

outlier_columns = [
    "Income",
    "Age",
    "Total_Spending"
] + spending_columns

for column in outlier_columns:

    lower = data[column].quantile(0.01)
    upper = data[column].quantile(0.99)

    data[column] = data[column].clip(
        lower=lower,
        upper=upper
    )

print("\nOUTLIER TREATMENT COMPLETED")

# ============================================================
# 7. EXPLORATORY DATA ANALYSIS
# ============================================================

# Income distribution
plt.figure(figsize=(9, 5))

sns.histplot(data["Income"], kde=True)

plt.title("Customer Income Distribution")
plt.xlabel("Income")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "income_distribution.png")
)

plt.close()

# Spending distribution
plt.figure(figsize=(9, 5))

sns.histplot(data["Total_Spending"], kde=True)

plt.title("Customer Total Spending Distribution")
plt.xlabel("Total Spending")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "spending_distribution.png")
)

plt.close()

# Education distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="Education",
    hue="Education",
    legend=False
)

plt.title("Customer Education Distribution")
plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "education_distribution.png")
)

plt.close()

# Correlation heatmap
numeric_data = data.select_dtypes(include=np.number)

plt.figure(figsize=(16, 12))

sns.heatmap(
    numeric_data.corr(),
    cmap="coolwarm",
    center=0
)

plt.title("Customer Data Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "correlation_heatmap.png")
)

plt.close()

print("\nEDA VISUALIZATIONS SAVED")

# ============================================================
# 8. FEATURE SELECTION
# ============================================================

# Remove identifiers, raw dates and constant columns.
# Year_Birth is represented through Age.
# Dt_Customer is represented through customer tenure.

drop_columns = [
    "ID",
    "Year_Birth",
    "Dt_Customer",
    "Z_CostContact",
    "Z_Revenue"
]

model_data = data.drop(
    columns=drop_columns,
    errors="ignore"
)

# One-hot encode categorical variables
features = pd.get_dummies(
    model_data,
    columns=["Education", "Marital_Status"],
    dtype=int
)

# Handle any remaining invalid numerical values
features = features.replace(
    [np.inf, -np.inf],
    np.nan
)

features = features.fillna(features.median())

print("\nFEATURE SELECTION COMPLETED")
print("Number of selected features:", features.shape[1])
print("Feature matrix shape:", features.shape)

# ============================================================
# 9. FEATURE SCALING
# ============================================================

scaler = StandardScaler()

scaled_data = scaler.fit_transform(features)

scaled_df = pd.DataFrame(
    scaled_data,
    columns=features.columns
)

print("\nFEATURE SCALING COMPLETED")

print("Scaled data shape:", scaled_data.shape)

# ============================================================
# 10. PRINCIPAL COMPONENT ANALYSIS - PCA
# ============================================================

# First determine the explained variance of all components

pca_full = PCA()

pca_full.fit(scaled_data)

cumulative_variance = np.cumsum(
    pca_full.explained_variance_ratio_
)

print("\nPCA EXPLAINED VARIANCE")

for i, variance in enumerate(cumulative_variance[:10]):
    print(
        f"First {i+1} components: "
        f"{variance*100:.2f}%"
    )

# PCA with two components
pca_2d = PCA(n_components=2)

pca_2d_data = pca_2d.fit_transform(scaled_data)

pca_2d_df = pd.DataFrame(
    pca_2d_data,
    columns=["PC1", "PC2"]
)

# PCA with three components
pca_3d = PCA(n_components=3)

pca_3d_data = pca_3d.fit_transform(scaled_data)

pca_3d_df = pd.DataFrame(
    pca_3d_data,
    columns=["PC1", "PC2", "PC3"]
)

print("\nPCA 2D EXPLAINED VARIANCE:",
      round(sum(pca_2d.explained_variance_ratio_) * 100, 2), "%")

print("PCA 3D EXPLAINED VARIANCE:",
      round(sum(pca_3d.explained_variance_ratio_) * 100, 2), "%")

# PCA 2D visualization
plt.figure(figsize=(9, 6))

plt.scatter(
    pca_2d_df["PC1"],
    pca_2d_df["PC2"],
    alpha=0.5
)

plt.title("Customer Data - PCA 2D Projection")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "pca_2d.png")
)

plt.close()

# PCA 3D visualization
fig = plt.figure(figsize=(10, 7))

ax = fig.add_subplot(111, projection="3d")

ax.scatter(
    pca_3d_df["PC1"],
    pca_3d_df["PC2"],
    pca_3d_df["PC3"],
    alpha=0.5
)

ax.set_title("Customer Data - PCA 3D Projection")

ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "pca_3d.png")
)

plt.close()

# PCA explained variance visualization
plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance * 100,
    marker="o"
)

plt.axhline(
    y=90,
    linestyle="--",
    label="90% Variance"
)

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance (%)")
plt.title("PCA Cumulative Explained Variance")
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "pca_explained_variance.png")
)

plt.close()

print("\nPCA COMPLETED")

# ============================================================
# 11. K-MEANS - ELBOW METHOD
# ============================================================

inertia_values = []

k_values = range(2, 11)

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    model.fit(scaled_data)

    inertia_values.append(model.inertia_)

# Plot elbow curve
plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.title("K-Means Elbow Method")

plt.xticks(list(k_values))

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "elbow_method.png")
)

plt.close()

print("\nELBOW METHOD COMPLETED")

# ============================================================
# 12. SILHOUETTE SCORE
# ============================================================

silhouette_values = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    labels = model.fit_predict(scaled_data)

    score = silhouette_score(
        scaled_data,
        labels
    )

    silhouette_values.append(score)

    print(
        f"K = {k}, "
        f"Silhouette Score = {score:.4f}"
    )

# Select highest silhouette score
best_k = list(k_values)[
    np.argmax(silhouette_values)
]

print("\nBEST K ACCORDING TO SILHOUETTE:", best_k)

# Plot silhouette scores
plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    silhouette_values,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")

plt.title("Silhouette Score Comparison")

plt.xticks(list(k_values))

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "silhouette_scores.png")
)

plt.close()

# ============================================================
# 13. FINAL K-MEANS MODEL
# ============================================================

kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=20
)

cluster_labels = kmeans.fit_predict(scaled_data)

data["Cluster"] = cluster_labels

print("\nK-MEANS CLUSTERING COMPLETED")

print("\nCUSTOMER DISTRIBUTION")

print(data["Cluster"].value_counts().sort_index())

# ============================================================
# 14. PCA CLUSTER VISUALIZATION
# ============================================================

# 2D PCA visualization with cluster labels
plt.figure(figsize=(10, 7))

sns.scatterplot(
    x=pca_2d_df["PC1"],
    y=pca_2d_df["PC2"],
    hue=data["Cluster"].astype(str),
    palette="Set2",
    s=45
)

plt.title("Customer Segmentation - PCA 2D")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "cluster_pca_2d.png")
)

plt.close()

# 3D PCA visualization with cluster labels
fig = plt.figure(figsize=(11, 8))

ax = fig.add_subplot(111, projection="3d")

scatter = ax.scatter(
    pca_3d_df["PC1"],
    pca_3d_df["PC2"],
    pca_3d_df["PC3"],
    c=cluster_labels,
    cmap="viridis",
    alpha=0.65
)

ax.set_title("Customer Segmentation - PCA 3D")

ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")

fig.colorbar(scatter, ax=ax, label="Cluster")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "cluster_pca_3d.png")
)

plt.close()

# ============================================================
# 15. CLUSTER ANALYSIS
# ============================================================

profile_columns = [
    "Age",
    "Income",
    "Total_Spending",
    "Total_Purchases",
    "Recency",
    "NumWebVisitsMonth",
    "Family_Kids",
    "Total_Campaign_Accepted"
]

cluster_profile = data.groupby("Cluster")[
    profile_columns
].mean().round(2)

cluster_profile["Customer_Count"] = (
    data.groupby("Cluster").size()
)

cluster_profile["Customer_Percentage"] = (
    data.groupby("Cluster").size() /
    len(data) * 100
).round(2)

print("\nCLUSTER PROFILES")

print(cluster_profile)

# ============================================================
# 16. CUSTOMER PERSONA GENERATION
# ============================================================

overall_spending = data["Total_Spending"].median()
overall_income = data["Income"].median()

persona_names = {}

for cluster in cluster_profile.index:

    spending = cluster_profile.loc[
        cluster, "Total_Spending"
    ]

    income = cluster_profile.loc[
        cluster, "Income"
    ]

    purchases = cluster_profile.loc[
        cluster, "Total_Purchases"
    ]

    if spending >= overall_spending * 1.2:
        if income >= overall_income:
            persona = "High-Value Customers"
        else:
            persona = "High-Spending Budget Customers"

    elif spending <= overall_spending * 0.5:
        persona = "Low-Engagement Customers"

    elif purchases >= data["Total_Purchases"].median():
        persona = "Regular Purchasing Customers"

    else:
        persona = "Moderate-Value Customers"

    persona_names[cluster] = persona

data["Customer_Persona"] = data["Cluster"].map(
    persona_names
)

cluster_profile["Customer_Persona"] = pd.Series(
    persona_names
)

print("\nCUSTOMER PERSONAS")

for cluster, persona in persona_names.items():

    print(f"\nCluster {cluster}: {persona}")

    print(
        "Customers:",
        cluster_profile.loc[cluster, "Customer_Count"]
    )

    print(
        "Average Spending:",
        cluster_profile.loc[cluster, "Total_Spending"]
    )

    print(
        "Average Income:",
        cluster_profile.loc[cluster, "Income"]
    )

# ============================================================
# 17. BUSINESS INSIGHTS VISUALIZATION
# ============================================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=cluster_profile.reset_index(),
    x="Cluster",
    y="Total_Spending",
    hue="Cluster",
    palette="viridis",
    legend=False
)

plt.title("Average Customer Spending by Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Average Spending")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "cluster_spending.png")
)

plt.close()

# Customer count per cluster
plt.figure(figsize=(9, 5))

sns.countplot(
    data=data,
    x="Cluster",
    hue="Cluster",
    palette="Set2",
    legend=False
)

plt.title("Customer Distribution Across Clusters")
plt.xlabel("Cluster")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "cluster_distribution.png")
)

plt.close()

# ============================================================
# 18. FINAL MODEL EVALUATION
# ============================================================

final_silhouette = silhouette_score(
    scaled_data,
    cluster_labels
)

print("\n" + "=" * 65)
print("FINAL MODEL EVALUATION")
print("=" * 65)

print("Optimal K selected:", best_k)
print("Final Silhouette Score:", round(final_silhouette, 4))
print("Total Customers:", len(data))
print("Total Clusters:", data["Cluster"].nunique())

# ============================================================
# 19. EXPORT PROJECT RESULTS
# ============================================================

# Save cleaned dataset
data.to_csv(
    os.path.join(OUTPUT_DIR, "cleaned_customer_data.csv"),
    index=False
)

# Save scaled features
scaled_df.to_csv(
    os.path.join(OUTPUT_DIR, "scaled_customer_features.csv"),
    index=False
)

# Save PCA datasets
pca_2d_df.to_csv(
    os.path.join(OUTPUT_DIR, "pca_2d_results.csv"),
    index=False
)

pca_3d_df.to_csv(
    os.path.join(OUTPUT_DIR, "pca_3d_results.csv"),
    index=False
)

# Save customer segmentation results
data[["ID", "Cluster", "Customer_Persona"]].to_csv(
    os.path.join(OUTPUT_DIR, "customer_segments.csv"),
    index=False
)

# Save cluster profiles
cluster_profile.to_csv(
    os.path.join(OUTPUT_DIR, "customer_persona_profiles.csv")
)

# Save model evaluation scores
evaluation_df = pd.DataFrame({
    "K": list(k_values),
    "Inertia": inertia_values,
    "Silhouette_Score": silhouette_values
})

evaluation_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_evaluation.csv"),
    index=False
)

# Save trained models
joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "scaler.pkl")
)

joblib.dump(
    pca_2d,
    os.path.join(MODEL_DIR, "pca_2d.pkl")
)

joblib.dump(
    pca_3d,
    os.path.join(MODEL_DIR, "pca_3d.pkl")
)

joblib.dump(
    kmeans,
    os.path.join(MODEL_DIR, "kmeans_model.pkl")
)

# Save feature names for future predictions
joblib.dump(
    list(features.columns),
    os.path.join(MODEL_DIR, "feature_names.pkl")
)

# ============================================================
# 20. PROJECT COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("PROJECT 3 PIPELINE COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nOUTPUT DIRECTORY:", OUTPUT_DIR)

print("\nGenerated Files:")
print("- Cleaned customer data")
print("- Scaled customer features")
print("- PCA 2D and 3D datasets")
print("- Customer segmentation results")
print("- Customer persona profiles")
print("- Model evaluation results")
print("- Elbow and silhouette graphs")
print("- PCA and cluster visualizations")
print("- Saved machine learning models")

print("\nThank you for completing DecodeLabs Project 3!")
