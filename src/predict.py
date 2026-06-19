import numpy as np
import pandas as pd
from typing import List, Union, Any
import joblib
import os
import tensorflow as tf
from tensorflow.keras.models import load_model

def forecast_future(
    model: Union[tf.keras.Model, Any],
    model_name: str,
    df_history: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    scaler_X: any,
    scaler_y: any,
    horizon: int = 30,
    sequence_length: int = 20
) -> pd.DataFrame:
    """
    Performs recursive multi-step forecasting for the next N days.
    
    Parameters:
    -----------
    model : Union[tf.keras.Model, Any]
        Trained model object (scikit-learn, xgboost, or keras).
    model_name : str
        Name of the model (e.g. 'Linear Regression', 'LSTM').
    df_history : pd.DataFrame
        Historical DataFrame containing stock prices and technical indicators.
        Must end at the last day of the historical dataset.
    feature_cols : List[str]
        List of feature column names.
    target_col : str
        Target column name (usually 'Close').
    scaler_X : MinMaxScaler
        Scaler used for features.
    scaler_y : MinMaxScaler
        Scaler used for target.
    horizon : int, default 30
        Number of days to forecast into the future.
    sequence_length : int, default 20
        Lookback sequence length (only used for LSTM).
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns 'Date' and 'Predicted_Close' for the forecast period.
    """
    df_temp = df_history.copy().sort_values('Date').reset_index(drop=True)
    
    # Generate future dates (skipping weekends if we want to model trading days, 
    # but standard is to use pandas bdate_range for business days)
    last_date = df_temp['Date'].iloc[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)
    
    forecasts = []
    
    # We will do a day-by-day recursive simulation
    for i in range(horizon):
        current_date = future_dates[i]
        
        # 1. Re-calculate contemporary indicators for the historical/simulated data so far
        df_temp['MA_20'] = df_temp['Close'].rolling(window=20).mean()
        df_temp['MA_50'] = df_temp['Close'].rolling(window=50).mean()
        df_temp['MA_100'] = df_temp['Close'].rolling(window=100).mean()
        df_temp['Daily_Return'] = df_temp['Close'].pct_change()
        df_temp['Volatility_20'] = df_temp['Daily_Return'].rolling(window=20).std()
        
        # 2. Re-calculate lag-1 features
        df_temp['Close_Lag1'] = df_temp['Close'].shift(1)
        df_temp['Open_Lag1'] = df_temp['Open'].shift(1)
        df_temp['High_Lag1'] = df_temp['High'].shift(1)
        df_temp['Low_Lag1'] = df_temp['Low'].shift(1)
        df_temp['Volume_Lag1'] = df_temp['Volume'].shift(1)
        df_temp['MA20_Lag1'] = df_temp['MA_20'].shift(1)
        df_temp['MA50_Lag1'] = df_temp['MA_50'].shift(1)
        df_temp['MA100_Lag1'] = df_temp['MA_100'].shift(1)
        df_temp['DailyReturn_Lag1'] = df_temp['Daily_Return'].shift(1)
        df_temp['Volatility20_Lag1'] = df_temp['Volatility_20'].shift(1)
        
        # Create a new row for the day we want to predict
        # The features for predicting Close at day T+1 are the Lag1 features (which correspond to day T)
        # So we can construct a feature vector from the last row of df_temp
        last_row = df_temp.iloc[-1]
        
        feature_dict = {
            'Close_Lag1': last_row['Close'],
            'Open_Lag1': last_row['Open'],
            'High_Lag1': last_row['High'],
            'Low_Lag1': last_row['Low'],
            'Volume_Lag1': last_row['Volume'],
            'MA20_Lag1': last_row['MA_20'],
            'MA50_Lag1': last_row['MA_50'],
            'MA100_Lag1': last_row['MA_100'],
            'DailyReturn_Lag1': last_row['Daily_Return'],
            'Volatility20_Lag1': last_row['Volatility_20']
        }
        
        # Convert to numpy array in the correct feature order
        feature_vector = np.array([feature_dict[col] for col in feature_cols]).reshape(1, -1)
        
        # Scale features
        feature_vector_scaled = scaler_X.transform(feature_vector)
        
        # 3. Predict the close price
        if model_name == "LSTM":
            # For LSTM, we need the last sequence_length of scaled feature vectors
            # Let's scale all recent rows in df_temp to get the correct 3D input sequence
            recent_rows = df_temp.tail(sequence_length)
            
            # Construct the features for these recent rows
            recent_features = []
            for idx in range(len(recent_rows)):
                row_idx = recent_rows.iloc[idx]
                f_dict = {
                    'Close_Lag1': row_idx['Close_Lag1'],
                    'Open_Lag1': row_idx['Open_Lag1'],
                    'High_Lag1': row_idx['High_Lag1'],
                    'Low_Lag1': row_idx['Low_Lag1'],
                    'Volume_Lag1': row_idx['Volume_Lag1'],
                    'MA20_Lag1': row_idx['MA20_Lag1'],
                    'MA50_Lag1': row_idx['MA50_Lag1'],
                    'MA100_Lag1': row_idx['MA100_Lag1'],
                    'DailyReturn_Lag1': row_idx['DailyReturn_Lag1'],
                    'Volatility20_Lag1': row_idx['Volatility20_Lag1']
                }
                # If there are NaN values (e.g. at the beginning of the series, though we tail), fill them with 0
                f_vec = [f_dict[col] if not pd.isna(f_dict[col]) else 0.0 for col in feature_cols]
                recent_features.append(f_vec)
                
            recent_features_scaled = scaler_X.transform(np.array(recent_features))
            # Shape for LSTM: (1, sequence_length, features)
            input_seq = recent_features_scaled.reshape(1, sequence_length, -1)
            
            pred_scaled = model.predict(input_seq, verbose=0)[0][0]
        else:
            # Traditional model
            pred_scaled = model.predict(feature_vector_scaled)[0]
            
        pred_close = scaler_y.inverse_transform(np.array([[pred_scaled]]))[0][0]
        forecasts.append(pred_close)
        
        # 4. Append the predicted close price to the dataframe to simulate next step
        # For the new row at day T+1:
        # - Close = predicted Close
        # - Open, High, Low = predicted Close (assumption for next-step features)
        # - Volume = last known volume
        new_row = {
            'Date': current_date,
            'Open': pred_close,
            'High': pred_close,
            'Low': pred_close,
            'Close': pred_close,
            'Volume': last_row['Volume']
        }
        df_temp = pd.concat([df_temp, pd.DataFrame([new_row])], ignore_index=True)
        
    return pd.DataFrame({
        'Date': future_dates,
        'Predicted_Close': forecasts
    })
