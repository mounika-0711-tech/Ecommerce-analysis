E-Commerce Customer Analytics

An end-to-end machine learning and business intelligence project that analyzes customer behavior, predicts churn, forecasts sales, and identifies product associations using real-world e-commerce transaction data.

This project combines data analytics, machine learning, and interactive visualization to help businesses make data-driven decisions for customer retention, revenue growth, and inventory optimization.

🚀 Features
📈 Customer Segmentation using RFM (Recency, Frequency, Monetary) analysis and K-Means clustering
🔮 Customer Churn Prediction using Random Forest Classification
💰 Sales Forecasting using Random Forest Regression
🛍️ Market Basket Analysis to identify frequently bought-together products
📊 Interactive Dashboard with real-time KPIs and visualizations
📑 Automated Report Generation with Excel export support
🎯 Business Recommendations based on analytics insights
🌐 Modern Web Interface for uploading datasets and exploring results
🖥️ Demo Screenshots

Add screenshots of your dashboard here.

Home Page
Dashboard
Churn Prediction
Customer Segmentation
Sales Forecast
Reports
🛠️ Tech Stack
Backend & Analytics
Python
Pandas
NumPy
Scikit-learn
Matplotlib
Seaborn
Frontend
HTML5
CSS3
JavaScript (ES6)
Libraries & Tools
Chart.js
Papa Parse
SheetJS (XLSX)
Font Awesome
📂 Project Structure
ecommerce-customer-analytics/
│
├── data/
│   └── Online Retail.xlsx
│
├── backend/
│   └── ecommerce_analysis.py
│
├── frontend/
│   └── index.html
│
├── screenshots/
│   ├── dashboard.png
│   ├── churn-analysis.png
│   └── forecasting.png
│
├── requirements.txt
├── README.md
└── LICENSE

Update the folder names above to match your actual project structure.

📊 Dataset

This project uses the Online Retail Dataset from the UCI Machine Learning Repository.

Dataset: Online Retail.xlsx
Source: UCI Machine Learning Repository – Online Retail Dataset
Transactions: 500,000+
Customers: 4,000+
Period: December 2010 – December 2011
Dataset Columns
InvoiceNo
StockCode
Description
Quantity
InvoiceDate
UnitPrice
CustomerID
Country
⚙️ Installation
1. Clone the Repository
git clone https://github.com/your-username/ecommerce-customer-analytics.git

cd ecommerce-customer-analytics
2. Create a Virtual Environment
python -m venv venv

Activate the environment:

Windows

venv\Scripts\activate

macOS/Linux

source venv/bin/activate
3. Install Dependencies
pip install -r requirements.txt

Example requirements.txt:

pandas
numpy
matplotlib
seaborn
scikit-learn
openpyxl
4. Download the Dataset

Download Online Retail.xlsx from the UCI repository and place it in the project folder.

▶️ Running the Project
Run the Python Analytics Engine
python ecommerce_analysis.py
Run the Frontend Dashboard

Open index.html in your browser.

Upload a CSV dataset with the following columns:

InvoiceNo
StockCode
Quantity
InvoiceDate
UnitPrice
CustomerID
🧠 Machine Learning Models
Module	Algorithm	Purpose
Customer Segmentation	K-Means Clustering	Identify customer groups
Churn Prediction	Random Forest Classifier	Predict customer churn
Sales Forecasting	Random Forest Regressor	Forecast future sales
Market Basket Analysis	Co-occurrence Analysis	Find product associations
📈 Key Metrics
Customer Lifetime Value (CLV)
Average Order Value (AOV)
Customer Churn Rate
Total Revenue
Active Customers
Sales Growth Trends
Customer Segment Distribution
💡 Business Insights

*This project helps businesses:

Identify high-value customers
Detect at-risk customers before churn
Improve customer retention strategies
Optimize inventory planning
Increase cross-selling opportunities
Forecast future revenue trends
🔮 Future Enhancements
Deep learning-based demand forecasting
Association rule mining using Apriori or FP-Growth
Real-time database integration
User authentication and role management
Cloud deployment with Docker
API integration using Flask or FastAPI
Live dashboard updates
