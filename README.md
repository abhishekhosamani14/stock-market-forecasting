---
title: Stock Market Forecasting System
emoji: 📈
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.45.0
app_file: app.py
pinned: false
---

# 📈 Stock Market Forecasting System

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.45.0-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-orange.svg)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12%2B-orange.svg?logo=tensorflow)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready Stock Market Forecasting System that fetches historical market data, performs Exploratory Data Analysis (EDA), trains multiple Machine Learning and Deep Learning models, compares their performance, and makes recursive price predictions for various horizons (7, 30, or 60 days).

---

## 🌟 Key Features

- **Real-Time Data Access**: Fetches historical stock data dynamically from Yahoo Finance (`yfinance`).
- **Technical Feature Engineering**: Constructs Simple Moving Averages (20, 50, 100 days), Daily Returns, rolling Volatility, and multi-day price lags.
- **Multiple Forecasting Engines**:
  - **Linear Regression**: Fast baseline regression.
  - **Random Forest Regressor**: Handles complex non-linear relations.
  - **XGBoost Regressor**: High-performance gradient boosted decision trees.
  - **LSTM Neural Network (TensorFlow/Keras)**: Captures deep sequential relationships.
- **Auto-Selection**: Compares models side-by-side using RMSE, MAE, and $R^2$, and auto-selects the best model.
- **Interactive Dashboards**:
  - Plotly Candlestick charts with overlayed moving averages.
  - Dynamic correlation heatmaps of indicators.
  - Comparison of actual vs. predicted validation sets.
  - Future price forecast charts with recursive day-by-day calculations.
- **Data Export**: Export future forecast predictions to CSV instantly.

---

## 🛠️ Tech Stack

- **Frontend/Dashboard**: Streamlit
- **Data Preprocessing & Manipulation**: Pandas, NumPy
- **Visualizations**: Plotly, Matplotlib, Seaborn
- **Machine Learning**: Scikit-Learn, XGBoost
- **Deep Learning**: TensorFlow / Keras (LSTM)
- **Data Source**: yfinance API

---

## 📂 Project Structure

```text
Stock-Market-Forecasting/
│
├── app.py                      # Main Streamlit Dashboard UI
├── requirements.txt            # Package Dependencies
├── README.md                   # Project Documentation & HF metadata
├── .gitignore                  # Python Git Ignore Rules
│
├── models/
│     ├── best_model.pkl        # Serialized best traditional ML model
│     ├── best_model_info.pkl   # Performance metadata and selected model name
│     ├── scaler_X.pkl          # Feature Min-Max Scaler
│     ├── scaler_y.pkl          # Target Min-Max Scaler
│     ├── linear_regression.pkl # Serialized Linear Regression model
│     ├── random_forest.pkl     # Serialized Random Forest model
│     ├── xgboost.pkl           # Serialized XGBoost model
│     └── lstm.keras            # Saved LSTM Keras neural network
│
├── data/
│     ├── stock_data.csv        # Cached downloaded stock historical dataset
│     └── test_stock_data.csv   # Cache for test verification run
│
├── src/
│     ├── data_loader.py        # Yahoo Finance downloader
│     ├── preprocessing.py      # Scaling, splitting, and sequencing inputs
│     ├── feature_engineering.py# Tech indicator builder and lagged feature generator
│     ├── train_model.py        # Pipelines for LR, RF, XGB, LSTM, & auto-selection
│     ├── evaluate.py           # Evaluation metrics: RMSE, MAE, R²
│     └── predict.py            # Recursive day-by-day future forecasting
│
├── notebooks/
│     ├── 01_EDA.ipynb          # Jupyter Notebook for exploratory analysis
│     └── 02_Model_Building.ipynb # Jupyter Notebook for model training & evaluation
│
├── images/
│     └── dashboard.png         # Screenshot mockup of the UI dashboard
│
└── utils/
      └── helper.py             # UI helpers, Plotly charting, and API caches
```

---

## 🚀 Installation & Local Run

Follow these steps to run the application locally:

### 1. Clone the repository
```bash
git clone https://github.com/<username>/Stock-Market-Forecasting.git
cd Stock-Market-Forecasting
```

### 2. Set up a virtual environment (Recommended)
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501` to view the system.

---

## 📈 Evaluation Metrics

All models are evaluated on a 20% out-of-sample chronological test set using the following metrics:
- **Root Mean Squared Error (RMSE)**: Measures the average magnitude of the prediction error.
- **Mean Absolute Error (MAE)**: Measures average absolute prediction error.
- **Coefficient of Determination ($R^2$ Score)**: Measures how well unseen samples are likely to be predicted by the model.

---

## 🔮 Future Improvements

1. **Additional Features**: Integrate sentiment analysis from Twitter/Reddit/Financial news APIs.
2. **Alternative Architectures**: Add Transformer (Attention) models and Prophet for comparison.
3. **Hyperparameter Tuning**: Introduce Bayesian Optimization for optimizing model hyperparameters.
4. **Order Simulation**: Add a simple paper-trading simulator to test forecast strategies.

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file or standard MIT terms for details.
