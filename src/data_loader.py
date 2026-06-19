import os
import pandas as pd
import yfinance as yf
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_stock_data(ticker: str, start_date: str, end_date: str, save_path: str = None) -> pd.DataFrame:
    """
    Downloads historical stock data for a given ticker and date range using yfinance.
    
    Parameters:
    -----------
    ticker : str
        The stock ticker symbol (e.g. 'AAPL', 'MSFT').
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : str
        End date in YYYY-MM-DD format.
    save_path : str, optional
        Path to save the downloaded data as a CSV.
        
    Returns:
    --------
    pd.DataFrame
        DataFrame containing the stock history.
    """
    logging.info(f"Downloading historical data for {ticker} from {start_date} to {end_date}...")
    try:
        # Download data
        stock = yf.Ticker(ticker)
        df = stock.history(start=start_date, end=end_date)
        
        if df.empty:
            raise ValueError(f"No stock data found for ticker '{ticker}' within the date range {start_date} to {end_date}.")
            
        # Reset index to make Date a column
        df = df.reset_index()
        
        # Ensure Date column is in standard datetime format (naive datetime, no timezone)
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
        
        # Save locally if save_path is provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False)
            logging.info(f"Data saved successfully to {save_path}")
            
        return df
        
    except Exception as e:
        logging.error(f"Error fetching data for ticker '{ticker}': {e}")
        raise e
