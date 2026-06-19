import os
import pandas as pd
import numpy as np
import joblib

from src.data_loader import load_stock_data
from src.feature_engineering import add_technical_indicators
from src.train_model import train_and_save_models
from src.predict import forecast_future

def main():
    print("=== STARTING PIPELINE END-TO-END VERIFICATION ===")
    
    ticker = "MSFT"
    start_date = "2024-01-01"
    end_date = "2025-12-31"
    
    # 1. Fetch data
    print("\n1. Testing Data Loader...")
    csv_path = "data/test_stock_data.csv"
    df = load_stock_data(ticker, start_date, end_date, csv_path)
    print(f"Loaded DataFrame with shape: {df.shape}")
    assert not df.empty, "DataFrame should not be empty!"
    assert os.path.exists(csv_path), "Data CSV file should have been written!"
    
    # 2. Feature Engineering
    print("\n2. Testing Feature Engineering...")
    df_featured = add_technical_indicators(df)
    print(f"Featured DataFrame columns: {df_featured.columns.tolist()}")
    assert "Close_Lag1" in df_featured.columns, "Lagged features missing!"
    assert "MA_20" in df_featured.columns, "Moving averages missing!"
    
    # 3. Training & Evaluation
    print("\n3. Testing Model Training Pipeline...")
    feature_cols = [
        'Close_Lag1', 'Open_Lag1', 'High_Lag1', 'Low_Lag1', 'Volume_Lag1',
        'MA20_Lag1', 'MA50_Lag1', 'MA100_Lag1', 'DailyReturn_Lag1', 'Volatility20_Lag1'
    ]
    target_col = 'Close'
    
    # Train and evaluate models, including LSTM
    # Using 3 epochs to make it super fast for test verification
    results = train_and_save_models(
        df=df_featured,
        feature_cols=feature_cols,
        target_col=target_col,
        models_dir="models",
        sequence_length=20,
        epochs=3,
        batch_size=32,
        train_lstm=True
    )
    
    print("\nModel Evaluation Results:")
    for model_name, metrics in results.items():
        print(f"{model_name}: RMSE={metrics['RMSE']:.4f}, MAE={metrics['MAE']:.4f}, R2={metrics['R2']:.4f}")
        
    assert len(results) == 4, "Should have evaluated 4 models (LR, RF, XGB, LSTM)!"
    assert os.path.exists("models/best_model_info.pkl"), "Best model info not saved!"
    
    # Load best model info
    best_info = joblib.load("models/best_model_info.pkl")
    best_name = best_info["model_name"]
    print(f"\nAutomatically Selected Best Model: {best_name}")
    
    # 4. Future Prediction
    print(f"\n4. Testing Multi-step Recursive Forecasting with {best_name}...")
    scaler_X = joblib.load("models/scaler_X.pkl")
    scaler_y = joblib.load("models/scaler_y.pkl")
    
    # Load selected model
    if best_name == "LSTM":
        from tensorflow.keras.models import load_model
        model = load_model("models/lstm.keras")
    elif best_name == "Linear Regression":
        model = joblib.load("models/linear_regression.pkl")
    elif best_name == "Random Forest":
        model = joblib.load("models/random_forest.pkl")
    else:
        model = joblib.load("models/xgboost.pkl")
        
    df_fc = forecast_future(
        model=model,
        model_name=best_name,
        df_history=df_featured,
        feature_cols=feature_cols,
        target_col=target_col,
        scaler_X=scaler_X,
        scaler_y=scaler_y,
        horizon=10,
        sequence_length=20
    )
    
    print("\n10-Day Forecast Head:")
    print(df_fc.head())
    
    assert len(df_fc) == 10, "Forecast length must match requested horizon of 10!"
    
    print("\n=== ALL PIPELINE CHECKS PASSED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
