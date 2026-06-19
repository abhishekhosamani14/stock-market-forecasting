import pandas as pd
import numpy as np
import plotly.graph_objects as go
import yfinance as yf
from typing import Dict, Any, Tuple
import logging

def get_stock_info(ticker_symbol: str) -> Dict[str, Any]:
    """
    Fetches basic stock information/metadata using yfinance.
    Uses extensive try-except blocks to prevent app crashes if yfinance throttling occurs.
    """
    info = {
        "symbol": ticker_symbol,
        "name": ticker_symbol,
        "current_price": 0.0,
        "change": 0.0,
        "change_pct": 0.0,
        "volume": 0,
        "currency": "USD",
        "summary": "No description available."
    }
    
    try:
        ticker = yf.Ticker(ticker_symbol)
        
        # Get history to calculate latest price and change
        hist = ticker.history(period="2d")
        if not hist.empty:
            close_prices = hist['Close'].values
            volumes = hist['Volume'].values
            if len(close_prices) >= 2:
                info["current_price"] = float(close_prices[-1])
                info["change"] = float(close_prices[-1] - close_prices[-2])
                info["change_pct"] = float((close_prices[-1] - close_prices[-2]) / close_prices[-2] * 100)
                info["volume"] = int(volumes[-1])
            elif len(close_prices) == 1:
                info["current_price"] = float(close_prices[0])
                info["volume"] = int(volumes[0])
                
        # Try to fetch company details safely
        try:
            ticker_info = ticker.info
            info["name"] = ticker_info.get("longName", ticker_symbol)
            info["currency"] = ticker_info.get("currency", "USD")
            info["summary"] = ticker_info.get("longBusinessSummary", "No description available.")
        except Exception:
            logging.warning(f"Could not retrieve full ticker info metadata for {ticker_symbol}.")
            
    except Exception as e:
        logging.error(f"Error fetching metadata for {ticker_symbol}: {e}")
        
    return info

def plot_candlestick(df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Creates an interactive Plotly Candlestick chart with 20, 50, and 100 day SMAs.
    """
    fig = go.Figure()
    
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df['Date'],
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Price'
    ))
    
    # Moving Averages (if present in DataFrame)
    if 'MA_20' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['MA_20'], name='20-day SMA', line=dict(color='orange', width=1.5)))
    if 'MA_50' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['MA_50'], name='50-day SMA', line=dict(color='blue', width=1.5)))
    if 'MA_100' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['MA_100'], name='100-day SMA', line=dict(color='purple', width=1.5)))
        
    fig.update_layout(
        title=f"{ticker} Candlestick Chart with Moving Averages",
        yaxis_title="Price",
        xaxis_title="Date",
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig

def plot_actual_vs_predicted(df_actual: pd.DataFrame, test_predictions: np.ndarray, train_ratio: float = 0.8) -> go.Figure:
    """
    Plots historical actual close prices vs. out-of-sample predicted close prices.
    """
    fig = go.Figure()
    
    # Determine the split point
    split_idx = int(len(df_actual) * train_ratio)
    test_dates = df_actual['Date'].iloc[split_idx:].values
    test_actual = df_actual['Close'].iloc[split_idx:].values
    
    # Trim predictions if there's any shape mismatch
    pred_len = len(test_predictions)
    test_dates = test_dates[-pred_len:]
    test_actual = test_actual[-pred_len:]
    
    # Plot Actual
    fig.add_trace(go.Scatter(
        x=test_dates,
        y=test_actual,
        mode='lines',
        name='Actual Close Price',
        line=dict(color='#00ffcc', width=2)
    ))
    
    # Plot Predicted
    fig.add_trace(go.Scatter(
        x=test_dates,
        y=test_predictions,
        mode='lines',
        name='Predicted Close Price (Test Set)',
        line=dict(color='#ff3366', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title="Model Validation: Actual vs. Predicted Prices (Out-of-Sample Test Set)",
        yaxis_title="Price",
        xaxis_title="Date",
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig

def plot_future_forecast(df_history: pd.DataFrame, df_forecast: pd.DataFrame, ticker: str, model_name: str) -> go.Figure:
    """
    Plots recent historical close prices alongside future forecasts.
    """
    fig = go.Figure()
    
    # Plot recent history (last 90 days to keep the chart clean)
    df_recent = df_history.tail(90)
    fig.add_trace(go.Scatter(
        x=df_recent['Date'],
        y=df_recent['Close'],
        mode='lines',
        name='Historical Close',
        line=dict(color='#3399ff', width=2)
    ))
    
    # Plot Forecast
    # Append the last history point to the forecast so the line is continuous
    last_hist_row = df_recent.iloc[-1]
    forecast_dates = [last_hist_row['Date']] + list(df_forecast['Date'])
    forecast_prices = [last_hist_row['Close']] + list(df_forecast['Predicted_Close'])
    
    fig.add_trace(go.Scatter(
        x=forecast_dates,
        y=forecast_prices,
        mode='lines+markers',
        name=f'Forecast ({model_name})',
        line=dict(color='#ffcc00', width=2.5)
    ))
    
    fig.update_layout(
        title=f"{ticker} - Future Price Forecast for Next {len(df_forecast)} Days ({model_name})",
        yaxis_title="Price",
        xaxis_title="Date",
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig
