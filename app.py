import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
from datetime import datetime, timedelta
import logging
import plotly.graph_objects as go

from src.data_loader import load_stock_data
from src.feature_engineering import add_technical_indicators
from src.train_model import train_and_save_models
from src.predict import forecast_future
from utils.helper import get_stock_info, plot_candlestick, plot_actual_vs_predicted, plot_future_forecast

# Setup page layout
st.set_page_config(
    page_title="Stock Market Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for premium dark theme look
st.markdown("""
<style>
    /* Metric Card Styling */
    .metric-box {
        background-color: #1a1c23;
        border: 1px solid #2d3139;
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-label {
        font-size: 14px;
        color: #8c95a5;
        font-weight: 500;
        margin-bottom: 5px;
        text-transform: uppercase;
    }
    .metric-val {
        font-size: 28px;
        color: #ffffff;
        font-weight: 700;
    }
    .metric-change-up {
        font-size: 16px;
        color: #00e676;
        font-weight: 600;
        margin-top: 5px;
    }
    .metric-change-down {
        font-size: 16px;
        color: #ff1744;
        font-weight: 600;
        margin-top: 5px;
    }
    .best-model-badge {
        background-color: #00e676;
        color: #121212;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Main Application Title
st.title("📈 Stock Market Forecasting System")
st.markdown("An advanced AI/ML forecasting platform utilizing Linear Regression, Random Forests, XGBoost, and LSTMs.")

# Setup Session State to prevent loss of trained model state on interface adjustments
if 'trained' not in st.session_state:
    st.session_state.trained = False
    st.session_state.df_raw = None
    st.session_state.df_featured = None
    st.session_state.eval_results = None
    st.session_state.best_model_name = None
    st.session_state.forecast_dfs = {}
    st.session_state.selected_ticker = ""
    st.session_state.test_preds = {}

# ----------------- SIDEBAR -----------------
st.sidebar.header("⚙️ Configuration")

# Stock Ticker input
ticker_list = ["AAPL", "TSLA", "MSFT", "GOOGL", "AMZN", "NVDA", "Custom"]
ticker_sel = st.sidebar.selectbox("Select Ticker Symbol", ticker_list, index=0)

if ticker_sel == "Custom":
    ticker = st.sidebar.text_input("Enter Custom Ticker", value="AAPL").upper().strip()
else:
    ticker = ticker_sel

# Date selector
default_start = datetime.now() - timedelta(days=365 * 2) # Default to past 2 years
start_date = st.sidebar.date_input("Start Date", value=default_start)
end_date = st.sidebar.date_input("End Date", value=datetime.now())

# Forecast Horizon
horizon = st.sidebar.slider("Forecast Horizon (Days)", min_value=7, max_value=60, value=30, step=1)

# Models to Train
st.sidebar.subheader("Select ML Models")
include_lr = st.sidebar.checkbox("Linear Regression", value=True)
include_rf = st.sidebar.checkbox("Random Forest", value=True)
include_xgb = st.sidebar.checkbox("XGBoost", value=True)
include_lstm = st.sidebar.checkbox("LSTM (TensorFlow)", value=True, help="Note: LSTM takes longer to train.")

# Features to use (Standard columns)
FEATURE_COLS = [
    'Close_Lag1', 'Open_Lag1', 'High_Lag1', 'Low_Lag1', 'Volume_Lag1',
    'MA20_Lag1', 'MA50_Lag1', 'MA100_Lag1', 'DailyReturn_Lag1', 'Volatility20_Lag1'
]
TARGET_COL = 'Close'

# Check if at least one model is selected
models_to_train = []
if include_lr: models_to_train.append("Linear Regression")
if include_rf: models_to_train.append("Random Forest")
if include_xgb: models_to_train.append("XGBoost")
if include_lstm: models_to_train.append("LSTM")

run_button = st.sidebar.button("🚀 Train & Forecast", use_container_width=True)

# Reset training status if configurations are modified
if st.session_state.selected_ticker != ticker:
    st.session_state.trained = False

# ----------------- PIPELINE EXECUTION -----------------
if run_button:
    if len(models_to_train) == 0:
        st.error("Please select at least one ML model to train.")
    elif start_date >= end_date:
        st.error("Start date must be before End date.")
    else:
        with st.spinner(f"Fetching data and training models for {ticker}..."):
            try:
                # 1. Load Data
                save_data_path = "data/stock_data.csv"
                df_raw = load_stock_data(ticker, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"), save_data_path)
                
                # Check if we have enough historical data to generate indicators
                # We need at least 100 days to calculate MA_100
                if len(df_raw) < 105:
                    st.error("Insufficient historical data for selected date range. Need at least 105 trading days to construct MA_100 and lagging features.")
                    st.stop()
                
                # 2. Add indicators (Feature Engineering)
                df_featured = add_technical_indicators(df_raw)
                
                # 3. Train models
                eval_results = train_and_save_models(
                    df=df_featured,
                    feature_cols=FEATURE_COLS,
                    target_col=TARGET_COL,
                    models_dir="models",
                    sequence_length=20,
                    epochs=15, # Quick training for interactive feel
                    batch_size=32,
                    train_lstm=include_lstm
                )
                
                # Filter results to only show selected models
                eval_results = {k: v for k, v in eval_results.items() if k in models_to_train}
                
                # Load scalers
                scaler_X = joblib.load("models/scaler_X.pkl")
                scaler_y = joblib.load("models/scaler_y.pkl")
                
                # 4. Generate Predictions & Forecasts
                forecast_dfs = {}
                test_preds = {}
                
                # Retrieve actual validation test data for plotting
                from src.preprocessing import prepare_data_for_regressors
                _, X_test_scaled, _, _, _, _ = prepare_data_for_regressors(df_featured, FEATURE_COLS, TARGET_COL)
                
                for model_name in models_to_train:
                    # Load model file
                    if model_name == "Linear Regression":
                        m = joblib.load("models/linear_regression.pkl")
                        p_scaled = m.predict(X_test_scaled)
                    elif model_name == "Random Forest":
                        m = joblib.load("models/random_forest.pkl")
                        p_scaled = m.predict(X_test_scaled)
                    elif model_name == "XGBoost":
                        m = joblib.load("models/xgboost.pkl")
                        p_scaled = m.predict(X_test_scaled)
                    elif model_name == "LSTM":
                        from tensorflow.keras.models import load_model
                        m = load_model("models/lstm.keras")
                        # For test set prediction, LSTM needs sequence formatting
                        from src.preprocessing import prepare_data_for_regressors, create_lstm_sequences
                        X_train_scaled, _, y_train_scaled, y_test_scaled, _, _ = prepare_data_for_regressors(df_featured, FEATURE_COLS, TARGET_COL)
                        X_test_prepended = np.vstack([X_train_scaled[-20:], X_test_scaled])
                        y_test_prepended = np.concatenate([y_train_scaled[-20:], y_test_scaled])
                        X_test_seq, _ = create_lstm_sequences(X_test_prepended, y_test_prepended, 20)
                        p_scaled = m.predict(X_test_seq, verbose=0).flatten()
                    
                    test_preds[model_name] = scaler_y.inverse_transform(p_scaled.reshape(-1, 1)).flatten()
                    
                    # Forecast future
                    fc_df = forecast_future(
                        model=m,
                        model_name=model_name,
                        df_history=df_featured,
                        feature_cols=FEATURE_COLS,
                        target_col=TARGET_COL,
                        scaler_X=scaler_X,
                        scaler_y=scaler_y,
                        horizon=horizon,
                        sequence_length=20
                    )
                    forecast_dfs[model_name] = fc_df
                
                # Determine best model from the selected ones
                best_model_name = min(eval_results, key=lambda k: eval_results[k]["RMSE"])
                
                # Cache results in Session State
                st.session_state.df_raw = df_raw
                st.session_state.df_featured = df_featured
                st.session_state.eval_results = eval_results
                st.session_state.best_model_name = best_model_name
                st.session_state.forecast_dfs = forecast_dfs
                st.session_state.test_preds = test_preds
                st.session_state.selected_ticker = ticker
                st.session_state.trained = True
                
                st.success("Models trained and forecasting complete!")
                
            except Exception as e:
                st.error(f"Error during training pipeline: {e}")
                logging.exception(e)

# ----------------- MAIN DASHBOARD -----------------
# Get Stock Metadata
metadata = get_stock_info(ticker)

# 1. Stock Information & KPI Header
col_desc, col_metric1, col_metric2, col_metric3 = st.columns([2, 1, 1, 1])

with col_desc:
    st.subheader(f"{metadata['name']} ({metadata['symbol']})")
    st.markdown(f"**Currency**: {metadata['currency']} | **Industry**: {metadata.get('industry', 'N/A')}")
    st.caption(metadata['summary'][:220] + "...")

with col_metric1:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">Latest Close Price</div>
        <div class="metric-val">${metadata['current_price']:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with col_metric2:
    change_color = "metric-change-up" if metadata['change'] >= 0 else "metric-change-down"
    plus_sign = "+" if metadata['change'] >= 0 else ""
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">Daily Change</div>
        <div class="metric-val">${metadata['current_price']:.2f}</div>
        <div class="{change_color}">{plus_sign}${metadata['change']:.2f} ({plus_sign}{metadata['change_pct']:.2f}%)</div>
    </div>
    """, unsafe_allow_html=True)

with col_metric3:
    formatted_volume = f"{metadata['volume']:,}"
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">Volume</div>
        <div class="metric-val">{formatted_volume}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

if st.session_state.trained:
    # Set up tabs for EDA, Performance, and Future Predictions
    tab1, tab2, tab3 = st.tabs(["📊 Exploratory Data Analysis", "📈 Validation & Model Comparison", "🔮 Future Price Forecast"])
    
    with tab1:
        st.subheader("Exploratory Data Analysis")
        st.markdown("Analyze historical closing prices, volumes, and standard technical indicators (Simple Moving Averages).")
        
        # Display Plotly Candlestick chart
        st.plotly_chart(plot_candlestick(st.session_state.df_featured, ticker), use_container_width=True)
        
        # Show correlation heatmap
        st.subheader("Technical Feature Correlation Heatmap")
        st.markdown("Investigate the correlations between lagged close prices, rolling simple moving averages, volumes, returns, and volatility.")
        
        # Calculate correlation matrix
        corr_cols = [TARGET_COL] + FEATURE_COLS
        corr_matrix = st.session_state.df_featured[corr_cols].corr()
        
        # Draw heatmap using Plotly
        fig_heat = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='Viridis',
            zmin=-1, zmax=1,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            hoverongaps = False
        ))
        fig_heat.update_layout(
            template="plotly_dark",
            height=500,
            margin=dict(l=100, r=40, t=40, b=100)
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    with tab2:
        st.subheader("Model Performance Comparison")
        st.markdown("Assess the prediction performance of the trained models on the validation (out-of-sample test) set.")
        
        # Performance Table
        metrics_df = pd.DataFrame(st.session_state.eval_results).T
        metrics_df.index.name = "Model Name"
        
        # Highlight best model
        best_name = st.session_state.best_model_name
        
        # Render the metrics
        st.dataframe(
            metrics_df.style.highlight_min(subset=["RMSE", "MAE"], color="#2c4c38", axis=0)
                          .highlight_max(subset=["R2"], color="#2c4c38", axis=0),
            use_container_width=True
        )
        
        st.markdown(f"🏆 **Best Performing Model**: <span class='best-model-badge'>{best_name}</span> (based on lowest RMSE)", unsafe_allow_html=True)
        
        # Compare actual vs predicted charts
        st.subheader("Validation Predictions Plot")
        selected_eval_model = st.selectbox("Select model validation to view:", list(st.session_state.eval_results.keys()))
        
        fig_val = plot_actual_vs_predicted(
            st.session_state.df_featured,
            st.session_state.test_preds[selected_eval_model],
            train_ratio=0.8
        )
        st.plotly_chart(fig_val, use_container_width=True)

    with tab3:
        st.subheader("Future Stock Price Forecasts")
        st.markdown(f"Predict price movements recursively for the next **{horizon} days**.")
        
        # Forecast Model Selector
        selected_fc_model = st.selectbox("Select forecasting model:", list(st.session_state.forecast_dfs.keys()), key="fc_select")
        forecast_df = st.session_state.forecast_dfs[selected_fc_model]
        
        # Display forecast chart
        fig_fc = plot_future_forecast(
            st.session_state.df_featured,
            forecast_df,
            ticker,
            selected_fc_model
        )
        st.plotly_chart(fig_fc, use_container_width=True)
        
        # Display predictions table and download button
        col_table, col_down = st.columns([2, 1])
        
        with col_table:
            st.write(f"**Predicted Close Prices ({selected_fc_model})**")
            # Format date for display
            formatted_fc_df = forecast_df.copy()
            formatted_fc_df['Date'] = formatted_fc_df['Date'].dt.strftime('%Y-%m-%d')
            formatted_fc_df['Predicted_Close'] = formatted_fc_df['Predicted_Close'].map('${:,.2f}'.format)
            st.dataframe(formatted_fc_df, height=300, use_container_width=True)
            
        with col_down:
            st.write("**Export Data**")
            st.markdown("Download the future forecast predictions as a CSV file for external analysis.")
            
            csv_data = forecast_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Predictions (CSV)",
                data=csv_data,
                file_name=f"{ticker}_forecast_{horizon}days_{selected_fc_model.replace(' ', '_')}.csv",
                mime="text/csv",
                use_container_width=True
            )
            
            # Show summary stats of forecast
            max_p = forecast_df['Predicted_Close'].max()
            min_p = forecast_df['Predicted_Close'].min()
            mean_p = forecast_df['Predicted_Close'].mean()
            
            st.markdown(f"""
            **Forecast Statistics ({selected_fc_model})**:
            - **Maximum Price**: ${max_p:.2f}
            - **Minimum Price**: ${min_p:.2f}
            - **Average Price**: ${mean_p:.2f}
            """)

else:
    # Call to action to train models
    st.info("👈 Set your parameters on the sidebar and click **Train & Forecast** to load the dashboard!")
    
    # Show basic historical chart prior to training
    with st.spinner(f"Loading historical overview chart for {ticker}..."):
        try:
            temp_df = load_stock_data(ticker, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
            temp_df = add_technical_indicators(temp_df)
            st.plotly_chart(plot_candlestick(temp_df, ticker), use_container_width=True)
        except Exception as e:
            st.warning(f"Could not load historical overview for {ticker}: {e}")
