import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculates key performance metrics for regression models:
    - Root Mean Squared Error (RMSE)
    - Mean Absolute Error (MAE)
    - R² Score
    
    Parameters:
    -----------
    y_true : np.ndarray
        True target values.
    y_pred : np.ndarray
        Predicted target values.
        
    Returns:
    --------
    Dict[str, float]
        Dictionary containing RMSE, MAE, and R² scores.
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    return {
        "RMSE": float(rmse),
        "MAE": float(mae),
        "R2": float(r2)
    }

def print_evaluation_report(model_name: str, metrics: Dict[str, float]):
    """
    Logs evaluation metrics in a standardized format.
    """
    print(f"=== {model_name} Evaluation Report ===")
    print(f"RMSE: {metrics['RMSE']:.4f}")
    print(f"MAE:  {metrics['MAE']:.4f}")
    print(f"R²:   {metrics['R2']:.4f}")
    print("=" * (26 + len(model_name)))
