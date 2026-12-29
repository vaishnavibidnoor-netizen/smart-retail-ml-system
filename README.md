# Smart Retail ML System

An interactive Streamlit dashboard that applies four machine learning methods to retail data: sales forecasting, purchase prediction, loyalty prediction and customer segmentation.

Built by Vaishnavi Bidnoor (Team InsightX) for an Internal Data Science Hackathon, 2026.

## Features

| Page | What it does | Method |
|---|---|---|
| Executive Dashboard | Shows total customers, average monthly sales, loyal customers and two charts | - |
| Data Insights | Previews the data and shows a correlation heatmap | - |
| Sales Forecast | Predicts monthly sales, with R², MSE and an actual vs predicted chart | Linear Regression |
| Purchase Decision | Predicts whether a customer buys, with accuracy and feature importance | Decision Tree |
| Loyalty Prediction | Predicts loyal customers, with accuracy and a confusion matrix | K-Nearest Neighbours |
| Customer Segmentation | Groups customers into 3 segments by income, purchase frequency and marketing spend | K-Means |

A slider in the sidebar changes the dataset size from 1,000 to 5,000 customers.

## Tech stack

Python, Streamlit, scikit-learn, pandas, NumPy, Matplotlib, Seaborn

## Run it locally

```bash
git clone https://github.com/vaishnavibidnoor-netizen/smart-retail-ml-system.git
cd smart-retail-ml-system
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at http://localhost:8501.

## About the data

The app generates its own **synthetic data**, so no dataset download is needed. The purchase and loyalty labels are created from simple rules on columns that the models can also see. The scores therefore show how the methods work, not how they would perform on real customers.

## Possible next steps

- Train and test on a real retail dataset
- Compare more models with cross-validation
- Let users upload their own CSV file
