import pandas as pd
import numpy as np

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds technical indicators and creates lagged features for forecasting.
    This ensures that to predict the 'Close' price at time t, we only use 
    information available at time t-1 (lagged features), preventing leakage.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Stock price DataFrame containing 'Open', 'High', 'Low', 'Close', 'Volume', 'Date'.
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with lagged technical indicators and features.
    """
    df = df.copy()
    df = df.sort_values('Date').reset_index(drop=True)
    
    # 1. Calculate contemporary indicators
    df['MA_20'] = df['Close'].rolling(window=20).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    df['MA_100'] = df['Close'].rolling(window=100).mean()
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volatility_20'] = df['Daily_Return'].rolling(window=20).std()
    
    # 2. Shift all features by 1 to create lagged predictors for predicting the current Close
    df['Close_Lag1'] = df['Close'].shift(1)
    df['Open_Lag1'] = df['Open'].shift(1)
    df['High_Lag1'] = df['High'].shift(1)
    df['Low_Lag1'] = df['Low'].shift(1)
    df['Volume_Lag1'] = df['Volume'].shift(1)
    df['MA20_Lag1'] = df['MA_20'].shift(1)
    df['MA50_Lag1'] = df['MA_50'].shift(1)
    df['MA100_Lag1'] = df['MA_100'].shift(1)
    df['DailyReturn_Lag1'] = df['Daily_Return'].shift(1)
    df['Volatility20_Lag1'] = df['Volatility_20'].shift(1)
    
    return df
