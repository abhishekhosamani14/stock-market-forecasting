import os
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, List
import logging

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from src.preprocessing import prepare_data_for_regressors, create_lstm_sequences
from src.evaluate import calculate_metrics, print_evaluation_report

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def build_lstm_model(input_shape: Tuple[int, int]) -> Sequential:
    """
    Builds a sequential LSTM model using Keras.
    """
    model = Sequential([
        LSTM(units=50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(units=30, return_sequences=False),
        Dropout(0.2),
        Dense(units=1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mean_squared_error')
    return model

def train_and_save_models(
    df: pd.DataFrame, 
    feature_cols: List[str], 
    target_col: str, 
    models_dir: str = "models",
    sequence_length: int = 20,
    epochs: int = 10,
    batch_size: int = 32,
    train_lstm: bool = True
) -> Dict[str, Dict[str, float]]:
    """
    Trains Linear Regression, Random Forest, XGBoost, and (optionally) LSTM models.
    Saves trained models, scalers, and selects the best model based on RMSE.
    
    Returns:
    --------
    Dict[str, Dict[str, float]]
        A dictionary containing the calculated metrics (RMSE, MAE, R2) for each model.
    """
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Prepare data
    X_train, X_test, y_train, y_test, scaler_X, scaler_y = prepare_data_for_regressors(
        df, feature_cols, target_col
    )
    
    # Save scalers immediately (essential for production forecasting)
    joblib.dump(scaler_X, os.path.join(models_dir, "scaler_X.pkl"))
    joblib.dump(scaler_y, os.path.join(models_dir, "scaler_y.pkl"))
    
    # We will compute the actual test prices (y_test in original scale) for evaluation
    y_test_actual = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
    
    results = {}
    trained_models = {}
    
    # 2. Linear Regression
    logging.info("Training Linear Regression...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_preds_scaled = lr_model.predict(X_test)
    lr_preds = scaler_y.inverse_transform(lr_preds_scaled.reshape(-1, 1)).flatten()
    lr_metrics = calculate_metrics(y_test_actual, lr_preds)
    results["Linear Regression"] = lr_metrics
    trained_models["Linear Regression"] = lr_model
    print_evaluation_report("Linear Regression", lr_metrics)
    joblib.dump(lr_model, os.path.join(models_dir, "linear_regression.pkl"))
    
    # 3. Random Forest
    logging.info("Training Random Forest Regressor...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_preds_scaled = rf_model.predict(X_test)
    rf_preds = scaler_y.inverse_transform(rf_preds_scaled.reshape(-1, 1)).flatten()
    rf_metrics = calculate_metrics(y_test_actual, rf_preds)
    results["Random Forest"] = rf_metrics
    trained_models["Random Forest"] = rf_model
    print_evaluation_report("Random Forest", rf_metrics)
    joblib.dump(rf_model, os.path.join(models_dir, "random_forest.pkl"))
    
    # 4. XGBoost
    logging.info("Training XGBoost Regressor...")
    xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, y_train)
    xgb_preds_scaled = xgb_model.predict(X_test)
    xgb_preds = scaler_y.inverse_transform(xgb_preds_scaled.reshape(-1, 1)).flatten()
    xgb_metrics = calculate_metrics(y_test_actual, xgb_preds)
    results["XGBoost"] = xgb_metrics
    trained_models["XGBoost"] = xgb_model
    print_evaluation_report("XGBoost", xgb_metrics)
    joblib.dump(xgb_model, os.path.join(models_dir, "xgboost.pkl"))
    
    # 5. LSTM (TensorFlow/Keras)
    if train_lstm:
        logging.info("Training LSTM Neural Network...")
        # Create sequences for training
        X_train_seq, y_train_seq = create_lstm_sequences(X_train, y_train, sequence_length)
        
        # Prepare test sequences
        # Prepend last sequence_length elements of X_train to X_test to make predictions match y_test shape
        X_test_prepended = np.vstack([X_train[-sequence_length:], X_test])
        y_test_prepended = np.concatenate([y_train[-sequence_length:], y_test])
        X_test_seq, _ = create_lstm_sequences(X_test_prepended, y_test_prepended, sequence_length)
        
        # Train LSTM
        lstm_model = build_lstm_model(input_shape=(sequence_length, len(feature_cols)))
        early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        
        lstm_model.fit(
            X_train_seq, y_train_seq,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            callbacks=[early_stopping],
            verbose=0 # Suppress output in logs
        )
        
        lstm_preds_scaled = lstm_model.predict(X_test_seq, verbose=0).flatten()
        lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled.reshape(-1, 1)).flatten()
        lstm_metrics = calculate_metrics(y_test_actual, lstm_preds)
        results["LSTM"] = lstm_metrics
        trained_models["LSTM"] = lstm_model
        print_evaluation_report("LSTM", lstm_metrics)
        
        # Keras models are saved using model.save()
        lstm_model.save(os.path.join(models_dir, "lstm.keras"))
    
    # 6. Select Best Model (lowest RMSE)
    best_model_name = min(results, key=lambda k: results[k]["RMSE"])
    logging.info(f"Automatically selected Best Model: {best_model_name}")
    
    # Save the best model configuration / copy to best_model.pkl
    best_model = trained_models[best_model_name]
    best_model_info = {
        "model_name": best_model_name,
        "metrics": results[best_model_name]
    }
    joblib.dump(best_model_info, os.path.join(models_dir, "best_model_info.pkl"))
    
    if best_model_name == "LSTM":
        # LSTM cannot be saved via joblib/pickle cleanly; we save it to its keras format and save a pointer
        # app.py will load it via load_model
        pass
    else:
        # Traditional model can be saved directly as best_model.pkl
        joblib.dump(best_model, os.path.join(models_dir, "best_model.pkl"))
        
    return results
