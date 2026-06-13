import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------
# 1. LOAD DATASET
# -------------------------------------

df = pd.read_csv("bank_fraud.csv", nrows=10000)

print("\nDataset Loaded Successfully")
print(df.head())

# -------------------------------------
# 2. BASIC INFORMATION
# -------------------------------------

print("\nDataset Shape")
print(df.shape)

print("\nColumns")
print(df.columns)

print("\nData Types")
print(df.dtypes)

print("\nMissing Values")
print(df.isnull().sum())

# -------------------------------------
# 3. HANDLE MISSING VALUES
# -------------------------------------

print("\nMissing Values Before Cleaning")
print(df.isnull().sum())

df["fraud_type"] = df["fraud_type"].fillna("No Fraud")

num_cols = df.select_dtypes(include=np.number).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

print("\nMissing Values After Cleaning")
print(df.isnull().sum())

# -------------------------------------
# 4. REMOVE DUPLICATES
# -------------------------------------

before = len(df)

df.drop_duplicates(inplace=True)

after = len(df)

duplicates_removed = before - after

print(f"\nDuplicates Removed = {duplicates_removed}")

# -------------------------------------
# 5. OUTLIER DETECTION
# -------------------------------------

def detect_outliers_iqr(data, column):

    q1 = data[column].quantile(0.25)
    q3 = data[column].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = data[
        (data[column] < lower)
        | (data[column] > upper)
    ]

    return outliers


outliers = detect_outliers_iqr(
    df,
    "transaction_amount"
)

print(
    f"\nOutliers in transaction_amount = {len(outliers)}"
)

# -------------------------------------
# 6. DESCRIPTIVE STATISTICS
# -------------------------------------

print("\nStatistical Summary")

summary_stats = df.describe()

print(summary_stats)

# -------------------------------------
# 7. FRAUD DISTRIBUTION
# -------------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    x="is_fraud",
    data=df
)

plt.title("Fraud vs Non Fraud Transactions")

plt.savefig(
    "fraud_distribution.png"
)

plt.close()

# -------------------------------------
# 8. TRANSACTION AMOUNT DISTRIBUTION
# -------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    df["transaction_amount"],
    bins=50,
    kde=True
)

plt.title("Transaction Amount Distribution")

plt.savefig(
    "transaction_amount.png"
)

plt.close()

# -------------------------------------
# 9. FRAUD BY PAYMENT METHOD
# -------------------------------------

fraud_payment = pd.crosstab(
    df["payment_method"],
    df["is_fraud"]
)

fraud_payment.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title(
    "Fraud by Payment Method"
)

plt.ylabel("Count")

plt.savefig(
    "fraud_by_payment_method.png"
)

plt.close()

# -------------------------------------
# 10. FRAUD BY DEVICE TYPE
# -------------------------------------

fraud_device = pd.crosstab(
    df["device_type"],
    df["is_fraud"]
)

fraud_device.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title(
    "Fraud by Device Type"
)

plt.savefig(
    "fraud_by_device.png"
)

plt.close()

# -------------------------------------
# 11. FRAUD BY COUNTRY
# -------------------------------------

top_countries = (
    df.groupby("country")
      ["is_fraud"]
      .sum()
      .sort_values(ascending=False)
      .head(10)
)

plt.figure(figsize=(12, 6))

top_countries.plot(
    kind="bar"
)

plt.title(
    "Top Countries with Fraud"
)

plt.ylabel(
    "Fraud Count"
)

plt.savefig(
    "fraud_by_country.png"
)

plt.close()

# -------------------------------------
# 12. CORRELATION HEATMAP
# -------------------------------------

numeric_df = df.select_dtypes(
    include=np.number
)

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm"
)

plt.title(
    "Correlation Heatmap"
)

plt.savefig(
    "correlation_heatmap.png"
)

plt.close()

# -------------------------------------
# 13. FRAUD RATE
# -------------------------------------

fraud_rate = (
    df["is_fraud"].mean() * 100
)

fraud_transactions = (
    df["is_fraud"].sum()
)

print(
    f"\nFraud Rate = {fraud_rate:.2f}%"
)

# -------------------------------------
# 14. TOP FRAUD TYPES
# -------------------------------------

fraud_types = (
    df["fraud_type"]
    .value_counts()
)

print("\nFraud Types")

print(
    fraud_types
)

# -------------------------------------
# 15. HIGH VALUE FRAUDS
# -------------------------------------

high_value_fraud = df[
    df["is_fraud"] == 1
]

print("\nTop Fraud Transactions")

print(
    high_value_fraud[
        [
            "transaction_amount",
            "country",
            "payment_method",
            "device_type"
        ]
    ]
    .sort_values(
        by="transaction_amount",
        ascending=False
    )
    .head()
)

# -------------------------------------
# 16. GENERATE HTML REPORT
# -------------------------------------

html_report = f"""
<!DOCTYPE html>
<html>

<head>

<title>Bank Fraud Analysis Report</title>

<style>

body {{
    font-family: Arial;
    background-color: #f4f4f4;
    margin: 40px;
}}

.section {{
    background: white;
    padding: 20px;
    margin-bottom: 20px;
    border-radius: 10px;
}}

h1 {{
    color: #2c3e50;
}}

h2 {{
    color: #34495e;
}}

img {{
    width: 100%;
    max-width: 1000px;
    border: 1px solid #ccc;
}}

table {{
    border-collapse: collapse;
    width: 100%;
}}

table, th, td {{
    border: 1px solid black;
    padding: 8px;
}}

th {{
    background-color: #eaeaea;
}}

</style>

</head>

<body>

<h1>Bank Fraud Detection Analysis Report</h1>

<div class="section">

<h2>Dataset Overview</h2>

<p><b>Total Rows:</b> {len(df)}</p>

<p><b>Total Columns:</b> {len(df.columns)}</p>

<p><b>Fraud Transactions:</b> {fraud_transactions}</p>

<p><b>Fraud Rate:</b> {fraud_rate:.2f}%</p>

<p><b>Outliers Found:</b> {len(outliers)}</p>

<p><b>Duplicates Removed:</b> {duplicates_removed}</p>

</div>

<div class="section">

<h2>Missing Values</h2>

{df.isnull().sum().to_frame("Missing Values").to_html()}

</div>

<div class="section">

<h2>Statistical Summary</h2>

{summary_stats.to_html()}

</div>

<div class="section">

<h2>Fraud Type Distribution</h2>

{fraud_types.to_frame("Count").to_html()}

</div>

<div class="section">

<h2>Fraud Distribution</h2>

<img src="fraud_distribution.png">

</div>

<div class="section">

<h2>Transaction Amount Distribution</h2>

<img src="transaction_amount.png">

</div>

<div class="section">

<h2>Fraud by Payment Method</h2>

<img src="fraud_by_payment_method.png">

</div>

<div class="section">

<h2>Fraud by Device Type</h2>

<img src="fraud_by_device.png">

</div>

<div class="section">

<h2>Fraud by Country</h2>

<img src="fraud_by_country.png">

</div>

<div class="section">

<h2>Correlation Heatmap</h2>

<img src="correlation_heatmap.png">

</div>

<div class="section">

<h2>Conclusion</h2>

<ul>
<li>Fraud rate observed: {fraud_rate:.2f}%</li>
<li>{len(outliers)} transaction amount outliers detected.</li>
<li>{duplicates_removed} duplicate records removed.</li>
<li>Fraud patterns vary by country, device type, and payment method.</li>
</ul>

</div>

</body>
</html>
"""

with open(
    "bank_fraud_report.html",
    "w",
    encoding="utf-8"
) as f:
    f.write(html_report)

print("\nHTML Report Generated Successfully")
print("File saved as: bank_fraud_report.html")

print("\nAnalysis Completed Successfully")