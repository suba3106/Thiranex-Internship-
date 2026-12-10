
# ============================================================
# CUSTOMER SEGMENTATION USING MACHINE LEARNING
# Complete Data Analytics + Machine Learning Project
# ============================================================

# STEP 1: IMPORT LIBRARIES

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sns.set_theme(style="whitegrid")


# STEP 2: CREATE OUTPUT FOLDER

os.makedirs("output", exist_ok=True)

print("\n================================================")
print("       CUSTOMER SEGMENTATION PROJECT")
print("================================================")


# STEP 3: LOAD DATASET

df = pd.read_csv("Customer_Segmentation_Practice_Dataset.csv")

print("\nFIRST FIVE RECORDS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATASET INFORMATION")
df.info()

print("\nSTATISTICAL SUMMARY")
print(df.describe(include="all"))


# STEP 4: DATA CLEANING

cleaned_df = df.copy()

# Remove unnecessary spaces from text columns

text_columns = cleaned_df.select_dtypes(
    include="object"
).columns

for column in text_columns:
    cleaned_df[column] = cleaned_df[column].str.strip()

print("\nMISSING VALUES BEFORE CLEANING")
print(cleaned_df.isnull().sum())

print("\nDUPLICATE RECORDS")
print(cleaned_df.duplicated().sum())

# Remove duplicate customer IDs if available

if "Customer_ID" in cleaned_df.columns:
    cleaned_df = cleaned_df.drop_duplicates(
        subset=["Customer_ID"]
    )
else:
    cleaned_df = cleaned_df.drop_duplicates()

# Convert numeric columns safely

numeric_columns = [
    "Age",
    "Annual_Income_INR",
    "Purchases_12M",
    "Total_Spend_INR",
    "Days_Since_Last_Purchase"
]

for column in numeric_columns:
    if column in cleaned_df.columns:
        cleaned_df[column] = pd.to_numeric(
            cleaned_df[column],
            errors="coerce"
        )

# Fill missing numeric values with median

for column in numeric_columns:
    if column in cleaned_df.columns:
        cleaned_df[column] = cleaned_df[column].fillna(
            cleaned_df[column].median()
        )

# Fill missing text values

for column in text_columns:
    if column in cleaned_df.columns:
        cleaned_df[column] = cleaned_df[column].fillna(
            "Unknown"
        )

print("\nMISSING VALUES AFTER CLEANING")
print(cleaned_df.isnull().sum())

print("\nCLEANED DATASET SHAPE")
print(cleaned_df.shape)


# STEP 5: CHECK REQUIRED COLUMNS

features = [
    "Annual_Income_INR",
    "Purchases_12M",
    "Total_Spend_INR",
    "Days_Since_Last_Purchase"
]

required_columns = features + ["Age", "Gender", "City"]

missing_columns = [
    column for column in required_columns
    if column not in cleaned_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required dataset columns: {missing_columns}"
    )

if len(cleaned_df) < 3:
    raise ValueError(
        "At least 3 customer records are required."
    )

if cleaned_df[features].isnull().any().any():
    raise ValueError("Missing values remain in ML features.")

if not np.isfinite(cleaned_df[features].to_numpy()).all():
    raise ValueError("ML features contain infinite values.")

if (cleaned_df[features].nunique() <= 1).any():
    raise ValueError(
        "At least one ML feature has no variation. "
        "Check your dataset."
    )


# STEP 6: EXPLORATORY DATA ANALYSIS

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

print("\nAVERAGE AGE")
print(round(cleaned_df["Age"].mean(), 2))

print("\nAVERAGE ANNUAL INCOME")
print(round(cleaned_df["Annual_Income_INR"].mean(), 2))

print("\nAVERAGE CUSTOMER SPENDING")
print(round(cleaned_df["Total_Spend_INR"].mean(), 2))

print("\nCUSTOMERS BY CITY")
print(cleaned_df["City"].value_counts())

print("\nCUSTOMERS BY GENDER")
print(cleaned_df["Gender"].value_counts())


# STEP 7: DATA VISUALIZATION - EDA DASHBOARD

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.histplot(
    cleaned_df["Age"],
    bins=10,
    kde=True,
    ax=axes[0, 0]
)
axes[0, 0].set_title("Customer Age Distribution")

sns.countplot(
    data=cleaned_df,
    x="City",
    ax=axes[0, 1]
)
axes[0, 1].set_title("Customers by City")
axes[0, 1].tick_params(axis="x", rotation=45)

sns.scatterplot(
    data=cleaned_df,
    x="Annual_Income_INR",
    y="Total_Spend_INR",
    ax=axes[1, 0]
)
axes[1, 0].set_title("Annual Income vs Total Spending")

sns.boxplot(
    data=cleaned_df,
    y="Total_Spend_INR",
    ax=axes[1, 1]
)
axes[1, 1].set_title("Customer Spending Distribution")

plt.tight_layout()
plt.savefig("output/01_eda_dashboard.png", dpi=300)
plt.show()


# STEP 8: PREPARE DATA FOR MACHINE LEARNING

print("\n========== DATA PREPARATION ==========")

X = cleaned_df[features]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Feature scaling completed successfully.")


# STEP 9: ELBOW METHOD

print("\n========== ELBOW METHOD ==========")

# Test different cluster numbers

max_k = min(10, len(cleaned_df) - 1)

inertia_values = []

for k in range(1, max_k + 1):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    inertia_values.append(model.inertia_)

# Plot Elbow Graph

plt.figure(figsize=(9, 6))

plt.plot(
    range(1, max_k + 1),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method - Customer Segmentation")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.xticks(range(1, max_k + 1))
plt.grid(True)

plt.tight_layout()
plt.savefig("output/02_elbow_method.png", dpi=300)
plt.show()

print("Elbow graph saved successfully.")


# STEP 10: SILHOUETTE SCORE COMPARISON

print("\n========== SILHOUETTE SCORE ==========")

silhouette_results = []

for k in range(2, max_k + 1):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)

    silhouette_results.append({
        "Number_of_Clusters": k,
        "Silhouette_Score": round(score, 4)
    })

silhouette_df = pd.DataFrame(silhouette_results)

print("\nSILHOUETTE SCORE COMPARISON")
print(silhouette_df.to_string(index=False))

silhouette_df.to_csv(
    "output/Silhouette_Score_Comparison.csv",
    index=False
)

plt.figure(figsize=(9, 6))

plt.plot(
    silhouette_df["Number_of_Clusters"],
    silhouette_df["Silhouette_Score"],
    marker="o"
)

plt.title("Silhouette Score Comparison")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.xticks(silhouette_df["Number_of_Clusters"])
plt.grid(True)

plt.tight_layout()
plt.savefig("output/03_silhouette_comparison.png", dpi=300)
plt.show()


# STEP 11: SELECT NUMBER OF CLUSTERS

# Change this value after inspecting the Elbow graph
# and Silhouette Score comparison.

SELECTED_K = 4

if SELECTED_K > max_k or SELECTED_K < 2:
    raise ValueError(
        f"SELECTED_K must be between 2 and {max_k}"
    )

print("\nSELECTED NUMBER OF CLUSTERS:", SELECTED_K)


# STEP 12: TRAIN K-MEANS MODEL

print("\n========== K-MEANS MODEL TRAINING ==========")

kmeans = KMeans(
    n_clusters=SELECTED_K,
    random_state=42,
    n_init=10
)

cleaned_df["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nCUSTOMER CLUSTER ASSIGNMENTS")

print(
    cleaned_df[
        ["Customer_ID", "Cluster"]
    ].head(20)
)

print("\nCUSTOMERS IN EACH CLUSTER")

print(
    cleaned_df["Cluster"].value_counts().sort_index()
)


# STEP 13: MODEL EVALUATION

score = silhouette_score(
    X_scaled,
    cleaned_df["Cluster"]
)

print("\nFINAL SILHOUETTE SCORE")
print(round(score, 4))


# STEP 14: CLUSTER ANALYSIS

cluster_summary = cleaned_df.groupby(
    "Cluster"
)[features].mean().round(2)

print("\n========== CUSTOMER CLUSTER SUMMARY ==========")

print(cluster_summary)

cluster_summary.to_csv(
    "output/Cluster_Summary.csv"
)


# STEP 15: CUSTOMER SEGMENT LABELS

income_median = cleaned_df["Annual_Income_INR"].median()

spending_median = cleaned_df["Total_Spend_INR"].median()

recency_median = cleaned_df[
    "Days_Since_Last_Purchase"
].median()

cluster_names = {}

for cluster in cluster_summary.index:

    income = cluster_summary.loc[
        cluster, "Annual_Income_INR"
    ]

    spending = cluster_summary.loc[
        cluster, "Total_Spend_INR"
    ]

    days = cluster_summary.loc[
        cluster, "Days_Since_Last_Purchase"
    ]

    if spending >= spending_median and days <= recency_median:

        name = "High-Value Active Customers"

    elif spending >= spending_median and days > recency_median:

        name = "At-Risk High-Spending Customers"

    elif income >= income_median and spending < spending_median:

        name = "Potential Customers"

    else:

        name = "Regular Customers"

    cluster_names[cluster] = name

cleaned_df["Customer_Segment"] = cleaned_df[
    "Cluster"
].map(cluster_names)

print("\nCUSTOMER SEGMENT NAMES")

print(
    cleaned_df[
        ["Customer_ID", "Cluster", "Customer_Segment"]
    ].head(20)
)


# STEP 16: CUSTOMER SEGMENT DISTRIBUTION

segment_counts = cleaned_df[
    "Customer_Segment"
].value_counts()

plt.figure(figsize=(9, 6))

plt.pie(
    segment_counts.values,
    labels=segment_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Customer Segment Distribution")

plt.tight_layout()
plt.savefig("output/04_segment_distribution.png", dpi=300)
plt.show()


# STEP 17: CUSTOMER CLUSTER VISUALIZATION

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=cleaned_df,
    x="Annual_Income_INR",
    y="Total_Spend_INR",
    hue="Cluster",
    palette="viridis",
    s=100
)

plt.title("Customer Segmentation: Income vs Spending")

plt.tight_layout()
plt.savefig("output/05_customer_clusters.png", dpi=300)
plt.show()


# STEP 18: SPENDING BY GENDER

gender_spending = cleaned_df.groupby(
    "Gender"
)["Total_Spend_INR"].mean()

plt.figure(figsize=(8, 5))

gender_spending.plot(kind="bar")

plt.title("Average Spending by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Spending (INR)")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("output/06_gender_spending.png", dpi=300)
plt.show()


# STEP 19: CUSTOMER AGE GROUP ANALYSIS

cleaned_df["Age_Group"] = pd.cut(
    cleaned_df["Age"],
    bins=[0, 25, 35, 45, 55, np.inf],
    labels=["18-25", "26-35", "36-45", "46-55", "55+"]
)

age_spending = cleaned_df.groupby(
    "Age_Group",
    observed=False
)["Total_Spend_INR"].mean()

plt.figure(figsize=(8, 5))

age_spending.plot(kind="bar")

plt.title("Average Spending by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Average Spending (INR)")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("output/07_age_group_analysis.png", dpi=300)
plt.show()


# STEP 20: AVERAGE SPENDING BY CUSTOMER SEGMENT

segment_spending = cleaned_df.groupby(
    "Customer_Segment"
)["Total_Spend_INR"].mean().sort_values(
    ascending=False
)

plt.figure(figsize=(10, 5))

segment_spending.plot(kind="bar")

plt.title("Average Spending by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Average Spending (INR)")
plt.xticks(rotation=25)

plt.tight_layout()
plt.savefig("output/08_segment_spending.png", dpi=300)
plt.show()


# STEP 21: PRODUCT CATEGORY ANALYSIS (OPTIONAL)

if "Product_Category" in cleaned_df.columns:

    print("\n========== PRODUCT CATEGORY ANALYSIS ==========")

    category_counts = cleaned_df[
        "Product_Category"
    ].value_counts()

    print(category_counts)

    plt.figure(figsize=(9, 5))

    sns.countplot(
        data=cleaned_df,
        y="Product_Category",
        order=category_counts.index
    )

    plt.title("Popular Product Categories")
    plt.xlabel("Number of Customers")
    plt.ylabel("Product Category")

    plt.tight_layout()
    plt.savefig("output/09_product_category.png", dpi=300)
    plt.show()

else:

    print("\nProduct_Category column not found.")
    print("Product preference analysis skipped.")


# STEP 22: BUSINESS INSIGHTS

print("\n========== BUSINESS INSIGHTS ==========")

total_customers = len(cleaned_df)

print("\nTOTAL CUSTOMERS:", total_customers)

print("\nLARGEST CUSTOMER SEGMENT:")

print(segment_counts.idxmax())

print("\nAVERAGE CUSTOMER SPENDING:")

print(round(cleaned_df["Total_Spend_INR"].mean(), 2))

print("\nAVERAGE SPENDING BY SEGMENT:")

print(segment_spending.round(2))

print("\nBUSINESS RECOMMENDATIONS:")

print("1. Reward high-value customers with loyalty offers.")

print("2. Re-engage inactive customers through targeted campaigns.")

print("3. Encourage regular customers to purchase more.")

print("4. Offer personalized promotions to potential customers.")

print("5. Analyze customer spending patterns for better marketing.")


# STEP 23: EXPORT FINAL RESULTS

print("\n========== EXPORTING RESULTS ==========")

# Export complete customer segmentation results

cleaned_df.to_csv(
    "output/Customer_Segmentation_Results.csv",
    index=False
)

cleaned_df.to_excel(
    "output/Customer_Segmentation_Results.xlsx",
    index=False
)

# Export cluster centers in original units

centers = pd.DataFrame(
    scaler.inverse_transform(kmeans.cluster_centers_),
    columns=features
)

centers.to_csv(
    "output/Cluster_Centers.csv",
    index=False
)

# Export cluster summary

cluster_summary.to_excel(
    "output/Cluster_Summary.xlsx"
)


# STEP 24: FINAL PROJECT SUMMARY

print("\n================================================")
print("           PROJECT COMPLETED SUCCESSFULLY")
print("================================================")

print("\nDataset loaded successfully.")
print("Data cleaning completed.")
print("Exploratory data analysis completed.")
print("Data visualizations generated.")
print("Elbow method completed.")
print("Silhouette score comparison completed.")
print("K-Means clustering completed.")
print("Customer segments identified.")
print("Customer demographics analyzed.")
print("Business insights generated.")
print("Results exported successfully.")

print("\nCHECK THE OUTPUT FOLDER FOR ALL PROJECT FILES.")

print("\n================================================")
