"""
E-Commerce Customer Analytics - Fixed Version
All errors are resolved
"""

# Import packages with error handling
try:
    import pandas as pd
    import numpy as np
    print("✓ pandas and numpy loaded")
except ImportError as e:
    print(f"❌ Error: {e}")
    print("Please install: pip install pandas numpy")
    exit()

try:
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    print("✓ matplotlib loaded")
except ImportError as e:
    print(f"❌ Error: {e}")
    print("Please install: pip install matplotlib")
    exit()

try:
    import seaborn as sns
    print("✓ seaborn loaded")
except ImportError as e:
    print(f"❌ Error: {e}")
    print("Please install: pip install seaborn")
    exit()

try:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix, r2_score, mean_absolute_error, accuracy_score
    print("✓ scikit-learn loaded")
except ImportError as e:
    print(f"❌ Error: {e}")
    print("Please install: pip install scikit-learn")
    exit()

import warnings
warnings.filterwarnings('ignore')
import os

print("="*60)
print("E-COMMERCE CUSTOMER ANALYTICS PROJECT")
print("="*60)

# ============================================
# STEP 1: CHECK FOR DATA FILE
# ============================================
print("\n📂 Step 1: Checking for data file...")

# Check if file exists
if not os.path.exists('Online Retail.xlsx'):
    print("❌ ERROR: 'Online Retail.xlsx' not found!")
    print("\nPlease download the dataset:")
    print("1. Go to: https://archive.ics.uci.edu/ml/datasets/Online+Retail")
    print("2. Download 'Online Retail.xlsx'")
    print("3. Place it in this folder: " + os.getcwd())
    exit()

print("✓ Data file found!")

# ============================================
# STEP 2: LOAD AND CLEAN DATA
# ============================================
print("\n📂 Step 2: Loading and cleaning data...")

try:
    # Load data
    df = pd.read_excel('Online Retail.xlsx')
    print(f"✓ Loaded {len(df):,} transactions")
    
    # Clean data
    original_len = len(df)
    df = df[df['Quantity'] > 0]
    df = df.dropna(subset=['CustomerID'])
    df = df[df['UnitPrice'] > 0]
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    
    print(f"✓ After cleaning: {len(df):,} transactions (removed {original_len - len(df):,} invalid rows)")
    print(f"✓ Date range: {df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}")
    print(f"✓ Unique customers: {df['CustomerID'].nunique():,}")
    
except Exception as e:
    print(f"❌ Error loading data: {e}")
    exit()

# ============================================
# STEP 3: CUSTOMER SEGMENTATION (Clustering)
# ============================================
print("\n🎯 Step 3: Customer Segmentation (Clustering)...")

# Calculate RFM values
reference_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (reference_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalPrice': 'sum'
}).rename(columns={
    'InvoiceDate': 'Recency',
    'InvoiceNo': 'Frequency',
    'TotalPrice': 'Monetary'
})

print(f"✓ RFM data created for {len(rfm):,} customers")

# Handle outliers and prepare for clustering
rfm_log = np.log1p(rfm[['Recency', 'Frequency', 'Monetary']])
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_log)

# Perform K-means clustering
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Name clusters based on characteristics
cluster_means = rfm.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean()

# Smart naming based on data
cluster_names = {}
for cluster in range(4):
    recency = cluster_means.loc[cluster, 'Recency']
    frequency = cluster_means.loc[cluster, 'Frequency']
    monetary = cluster_means.loc[cluster, 'Monetary']
    
    if recency < 30 and frequency > 5:
        cluster_names[cluster] = 'Premium Customers'
    elif recency < 60 and frequency > 2:
        cluster_names[cluster] = 'Regular Customers'
    elif recency > 90:
        cluster_names[cluster] = 'At-Risk Customers'
    else:
        cluster_names[cluster] = 'New/Occasional Customers'

rfm['Segment'] = rfm['Cluster'].map(cluster_names)

# Display cluster summary - FIXED: removed CustomerID from agg
print("\n📊 Customer Segments:")
cluster_summary = rfm.groupby('Segment').agg({
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': 'mean'
}).round(2)

# Add count of customers in each segment
cluster_summary['Customer_Count'] = rfm.groupby('Segment').size()

print(cluster_summary)

# Visualize clusters
try:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Customer Segments Analysis', fontsize=14)

    segments = rfm['Segment'].unique()
    for idx, (metric, ax) in enumerate(zip(['Recency', 'Frequency', 'Monetary'], axes)):
        data_to_plot = [rfm[rfm['Segment'] == seg][metric].values for seg in segments]
        bp = ax.boxplot(data_to_plot, labels=segments, patch_artist=True)
        ax.set_title(f'{metric} by Segment', fontsize=10)
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.show()
except Exception as e:
    print(f"⚠️ Could not create visualization: {e}")

# ============================================
# STEP 4: CHURN PREDICTION (Classification)
# ============================================
print("\n🔮 Step 4: Churn Prediction Model...")

# Define churn (no purchase in last 90 days)
last_purchase = df.groupby('CustomerID')['InvoiceDate'].max()
churn_threshold = reference_date - pd.Timedelta(days=90)
rfm['Churn'] = (last_purchase < churn_threshold).astype(int)

print(f"✓ Churn rate: {rfm['Churn'].mean()*100:.1f}% of customers")

# Create additional features (simplified for speed)
print("✓ Creating features for customers...")
customer_features = []

# Process customers (show progress)
customers_list = list(rfm.index)
total_customers = len(customers_list)

for i, customer_id in enumerate(customers_list):
    if i % 1000 == 0:
        print(f"  Processing customer {i+1}/{total_customers}...")
    
    customer_data = df[df['CustomerID'] == customer_id]
    
    # Calculate average days between purchases
    if len(customer_data) > 1:
        invoice_dates = customer_data.groupby('InvoiceNo')['InvoiceDate'].min().sort_values()
        avg_days = invoice_dates.diff().dt.days.mean()
        avg_days = avg_days if not pd.isna(avg_days) else 0
    else:
        avg_days = 0
    
    features = {
        'Recency': rfm.loc[customer_id, 'Recency'],
        'Frequency': rfm.loc[customer_id, 'Frequency'],
        'Monetary': rfm.loc[customer_id, 'Monetary'],
        'Avg_Order_Value': customer_data['TotalPrice'].mean(),
        'Total_Items': customer_data['Quantity'].sum(),
        'Unique_Products': customer_data['StockCode'].nunique(),
        'Avg_Days_Between': avg_days,
        'Weekend_Purchases': (customer_data['InvoiceDate'].dt.weekday >= 5).mean() if len(customer_data) > 0 else 0
    }
    customer_features.append(features)

features_df = pd.DataFrame(customer_features, index=rfm.index)
features_df['Churn'] = rfm['Churn']

# Prepare data for model
X = features_df.drop('Churn', axis=1)
y = features_df['Churn']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Training data: {len(X_train)} customers")
print(f"✓ Testing data: {len(X_test)} customers")

# Train Random Forest
print("✓ Training Random Forest model...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight='balanced'
)
rf_model.fit(X_train, y_train)

# Evaluate
y_pred = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n📈 Churn Prediction Results:")
print(f"Accuracy: {accuracy*100:.1f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Stayed', 'Churned']))

# Confusion Matrix Visualization
try:
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Stayed', 'Churned'],
                yticklabels=['Stayed', 'Churned'])
    plt.title('Churn Prediction Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()
except Exception as e:
    print(f"⚠️ Could not create confusion matrix: {e}")

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n🔝 Top Features for Churn Prediction:")
for i, row in feature_importance.head(8).iterrows():
    print(f"  • {row['Feature']}: {row['Importance']:.3f}")

# ============================================
# STEP 5: SALES FORECASTING (Regression)
# ============================================
print("\n📈 Step 5: Sales Forecasting Model...")

# Prepare daily sales data
daily_sales = df.groupby(df['InvoiceDate'].dt.date)['TotalPrice'].sum().reset_index()
daily_sales.columns = ['Date', 'Sales']
daily_sales['Date'] = pd.to_datetime(daily_sales['Date'])
daily_sales = daily_sales.sort_values('Date')

print(f"✓ {len(daily_sales)} days of sales data")

# Create time features
print("✓ Creating time features...")
daily_sales['DayOfWeek'] = daily_sales['Date'].dt.dayofweek
daily_sales['Month'] = daily_sales['Date'].dt.month
daily_sales['DayOfMonth'] = daily_sales['Date'].dt.day
daily_sales['Weekend'] = (daily_sales['DayOfWeek'] >= 5).astype(int)

# Add lag features
for lag in [1, 7, 14]:
    daily_sales[f'Lag_{lag}'] = daily_sales['Sales'].shift(lag)

# Add rolling averages
for window in [7, 14]:
    daily_sales[f'Rolling_Mean_{window}'] = daily_sales['Sales'].rolling(window).mean()

# Drop rows with NaN
daily_sales = daily_sales.dropna()

print(f"✓ After feature creation: {len(daily_sales)} days")

# Prepare features for model
feature_cols = ['DayOfWeek', 'Month', 'DayOfMonth', 'Weekend',
                'Lag_1', 'Lag_7', 'Lag_14', 
                'Rolling_Mean_7', 'Rolling_Mean_14']

X = daily_sales[feature_cols]
y = daily_sales['Sales']

# Split data (last 30 days for testing)
split_idx = len(X) - 30
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"✓ Training: {len(X_train)} days, Testing: {len(X_test)} days")

# Train Random Forest Regressor
print("✓ Training Random Forest Regressor...")
rf_reg = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
rf_reg.fit(X_train, y_train)

# Predict and evaluate
y_pred = rf_reg.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print(f"\n📊 Sales Forecast Results:")
print(f"  • Mean Absolute Error: ${mae:,.2f}")
print(f"  • R² Score: {r2:.3f}")
print(f"  • MAPE: {mape:.1f}%")

# Plot forecast vs actual
try:
    plt.figure(figsize=(12, 6))
    dates = daily_sales['Date'].iloc[split_idx:]

    plt.plot(dates, y_test.values, label='Actual Sales', marker='o', linewidth=2, markersize=4)
    plt.plot(dates, y_pred, label='Predicted Sales', marker='x', linestyle='--', linewidth=2, markersize=4)
    plt.title('Sales Forecast: Actual vs Predicted (Last 30 Days)', fontsize=14)
    plt.xlabel('Date')
    plt.ylabel('Sales ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
except Exception as e:
    print(f"⚠️ Could not create forecast plot: {e}")

# ============================================
# STEP 6: MARKET BASKET ANALYSIS (Simplified)
# ============================================
print("\n🛒 Step 6: Market Basket Analysis...")

# Get top 30 products (faster analysis)
top_products = df['StockCode'].value_counts().head(30).index
basket_data = df[df['StockCode'].isin(top_products)]

# Create basket matrix
basket = pd.crosstab(
    basket_data['InvoiceNo'], 
    basket_data['StockCode']
).applymap(lambda x: 1 if x > 0 else 0)

print(f"✓ Analyzing {len(basket)} transactions with {len(top_products)} top products")

# Find product pairs
from itertools import combinations

# Create co-occurrence matrix
co_occurrence = {}
for item1, item2 in combinations(top_products, 2):
    co_occurrence[(item1, item2)] = 0

# Count co-occurrences
for idx, (_, transaction) in enumerate(basket.iterrows()):
    if idx % 500 == 0:
        print(f"  Processing transaction {idx+1}/{len(basket)}...")
    
    items = [product for product in top_products if transaction[product] == 1]
    if len(items) > 1:
        for item1, item2 in combinations(items, 2):
            if (item1, item2) in co_occurrence:
                co_occurrence[(item1, item2)] += 1
            elif (item2, item1) in co_occurrence:
                co_occurrence[(item2, item1)] += 1

# Get top pairs
top_pairs = []
for (item1, item2), count in co_occurrence.items():
    if count > 0:
        top_pairs.append({
            'Product 1': item1,
            'Product 2': item2,
            'Times_Bought_Together': count
        })

top_pairs_df = pd.DataFrame(top_pairs).sort_values('Times_Bought_Together', ascending=False).head(10)

print("\n🔗 Top 10 Frequently Bought Together Product Pairs:")
for i, row in top_pairs_df.iterrows():
    print(f"  • {row['Product 1']} & {row['Product 2']}: {row['Times_Bought_Together']} times")

# Get product descriptions for better insights
product_descriptions = df[['StockCode', 'Description']].drop_duplicates().set_index('StockCode')['Description'].to_dict()

# ============================================
# FINAL VISUALIZATION
# ============================================
print("\n📊 Step 7: Creating Final Visualizations...")

# Create dashboard
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('E-Commerce Customer Analytics Dashboard', fontsize=16, fontweight='bold')

# 1. Sales Trend (Last 90 days)
axes[0, 0].plot(daily_sales['Date'][-90:], daily_sales['Sales'][-90:], color='blue', alpha=0.7)
axes[0, 0].set_title('Daily Sales Trend (Last 90 Days)', fontsize=12)
axes[0, 0].set_xlabel('Date')
axes[0, 0].set_ylabel('Sales ($)')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].grid(True, alpha=0.3)

# 2. Customer Segments Distribution
segment_counts = rfm['Segment'].value_counts()
axes[0, 1].pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%', startangle=90)
axes[0, 1].set_title('Customer Segment Distribution', fontsize=12)

# 3. Churn Feature Importance
top_features = feature_importance.head(8)
axes[1, 0].barh(range(len(top_features)), top_features['Importance'])
axes[1, 0].set_yticks(range(len(top_features)))
axes[1, 0].set_yticklabels(top_features['Feature'])
axes[1, 0].set_title('Top Features for Churn Prediction', fontsize=12)
axes[1, 0].set_xlabel('Importance')
axes[1, 0].invert_yaxis()

# 4. Sales by Month
monthly_sales = daily_sales.groupby(daily_sales['Date'].dt.month)['Sales'].mean()
axes[1, 1].bar(monthly_sales.index, monthly_sales.values)
axes[1, 1].set_title('Average Monthly Sales', fontsize=12)
axes[1, 1].set_xlabel('Month')
axes[1, 1].set_ylabel('Average Sales ($)')
axes[1, 1].set_xticks(range(1, 13))

plt.tight_layout()
plt.show()

# ============================================
# FINAL SUMMARY
# ============================================
print("\n" + "="*60)
print("📋 PROJECT SUMMARY REPORT")
print("="*60)

print("\n✅ WHAT WE ACCOMPLISHED:")
print("  1. ✓ Customer Segmentation: Identified 4 distinct customer groups")
for segment in cluster_summary.index:
    count = int(cluster_summary.loc[segment, 'Customer_Count'])
    print(f"     • {segment}: {count} customers")
print("  2. ✓ Churn Prediction: Built model with Random Forest")
print(f"     • Accuracy: {accuracy*100:.1f}%")
print("  3. ✓ Sales Forecasting: Forecast future sales")
print(f"     • Forecast accuracy: {(1 - mape/100)*100:.1f}%")
print(f"     • Average daily sales: ${daily_sales['Sales'].mean():,.2f}")
print("  4. ✓ Market Basket Analysis: Found top product associations")

print("\n💡 BUSINESS RECOMMENDATIONS:")
print("  • Focus retention efforts on At-Risk customers (high value but inactive)")
print("  • Implement cross-selling for top product pairs identified")
print("  • Use churn model to identify customers needing engagement")
print("  • Adjust inventory based on sales forecast predictions")

print("\n📈 KEY METRICS:")
print(f"  • Total Revenue: ${df['TotalPrice'].sum():,.2f}")
print(f"  • Average Order Value: ${df.groupby('InvoiceNo')['TotalPrice'].sum().mean():,.2f}")
print(f"  • Customer Lifetime Value: ${rfm['Monetary'].mean():,.2f}")
print(f"  • Active Customers: {len(rfm[rfm['Recency'] <= 90]):,}")

print("\n" + "="*60)
print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
print("="*60)

# Save results to Excel
try:
    with pd.ExcelWriter('ecommerce_analysis_report.xlsx') as writer:
        rfm.to_excel(writer, sheet_name='Customer_Segments')
        feature_importance.to_excel(writer, sheet_name='Feature_Importance')
        top_pairs_df.to_excel(writer, sheet_name='Product_Pairs')
        daily_sales.to_excel(writer, sheet_name='Daily_Sales')
    
    print("\n📁 Analysis report saved to: ecommerce_analysis_report.xlsx")
except Exception as e:
    print(f"\n⚠️ Could not save Excel report: {e}")

print("\n✅ All done! Close the plots to exit.")
plt.show(block=True)