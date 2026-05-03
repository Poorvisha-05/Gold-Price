"""
Gold Price Prediction — Core ML Pipeline
==========================================
Multiple Linear Regression model for predicting Indian gold prices.
Dataset: MCX Gold price (24K per 10 grams, INR)

Key ML Steps:
  1. Data Loading & Cleaning
  2. Exploratory Data Analysis (EDA)
  3. Feature Engineering
  4. Train / Test Split
  5. Multiple Linear Regression Training
  6. Evaluation Metrics
  7. Price Conversion (22K/24K, 1g/1 sovereign)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATASET_PATH = os.path.join(os.path.dirname(__file__), "Dataset", "Gold Price.csv")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
SOVEREIGN_GRAMS = 8  # 1 sovereign = 8 grams
KARAT_22_FACTOR = 22 / 24  # ≈ 0.9167


# ---------------------------------------------------------------------------
# 1. Data Loading & Cleaning
# ---------------------------------------------------------------------------
def load_and_clean_data(path: str = DATASET_PATH) -> pd.DataFrame:
    """Load CSV, parse dates, handle missing/invalid values, sort by date."""
    df = pd.read_csv(path)

    # Parse dates
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    df.dropna(subset=["Date"], inplace=True)
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Ensure numeric columns
    numeric_cols = ["Price", "Open", "High", "Low", "Volume", "Chg%"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", ""), errors="coerce"
        )

    # Drop rows with NaN in critical columns
    df.dropna(subset=["Price", "Open", "High", "Low"], inplace=True)

    # Fill Volume NaN with 0 (holidays etc.)
    df["Volume"].fillna(0, inplace=True)
    df["Chg%"].fillna(0, inplace=True)

    return df


# ---------------------------------------------------------------------------
# 2. Feature Engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features for Multiple Linear Regression."""
    df = df.copy()

    # --- Time-based features ---
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["DayOfMonth"] = df["Date"].dt.day
    df["Quarter"] = df["Date"].dt.quarter
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

    # --- Price-based features ---
    df["Price_Range"] = df["High"] - df["Low"]  # Intraday volatility
    df["Price_Spread"] = df["Open"] - df["Price"]  # Open-Close spread
    df["HL_Ratio"] = df["High"] / df["Low"]  # High-Low ratio

    # --- Lag Features (previous N-day prices) ---
    for lag in [1, 2, 3, 5, 7]:
        df[f"Lag_{lag}"] = df["Price"].shift(lag)

    # --- Rolling Averages ---
    for window in [3, 7, 14, 30]:
        df[f"MA_{window}"] = df["Price"].rolling(window=window).mean()
        df[f"Std_{window}"] = df["Price"].rolling(window=window).std()

    # --- Momentum / Rate of Change ---
    df["Momentum_7"] = df["Price"] - df["Price"].shift(7)
    df["Momentum_30"] = df["Price"] - df["Price"].shift(30)
    df["ROC_7"] = df["Price"].pct_change(periods=7) * 100
    df["ROC_30"] = df["Price"].pct_change(periods=30) * 100

    # --- Volume features ---
    df["Volume_MA_7"] = df["Volume"].rolling(window=7).mean()

    # Drop rows with NaN introduced by lag/rolling
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df


# ---------------------------------------------------------------------------
# 3. Define Feature & Target
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "Open", "High", "Low", "Volume", "Chg%",
    "Year", "Month", "DayOfWeek", "DayOfMonth", "Quarter", "WeekOfYear",
    "Price_Range", "Price_Spread", "HL_Ratio",
    "Lag_1", "Lag_2", "Lag_3", "Lag_5", "Lag_7",
    "MA_3", "MA_7", "MA_14", "MA_30",
    "Std_3", "Std_7", "Std_14", "Std_30",
    "Momentum_7", "Momentum_30", "ROC_7", "ROC_30",
    "Volume_MA_7",
]
TARGET_COL = "Price"


# ---------------------------------------------------------------------------
# 4. Train / Test Split & Scaling
# ---------------------------------------------------------------------------
def prepare_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split into train/test sets and scale features."""
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=False  # time-series → no shuffle
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ---------------------------------------------------------------------------
# 5. Model Training
# ---------------------------------------------------------------------------
def train_models(X_train, y_train) -> dict:
    """Train multiple regression models."""
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
    return models


# ---------------------------------------------------------------------------
# 6. Evaluation Metrics
# ---------------------------------------------------------------------------
def evaluate_models(models, X_test, y_test) -> tuple:
    """Compute regression evaluation metrics for all models and find the best."""
    all_metrics = {}
    all_preds = {}
    best_model_name = None
    best_r2 = -float('inf')

    for name, model in models.items():
        y_pred = model.predict(X_test)
        all_preds[name] = y_pred
        r2 = r2_score(y_test, y_pred)
        
        metrics = {
            "MAE": mean_absolute_error(y_test, y_pred),
            "MSE": mean_squared_error(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "R2_Score": r2,
            "MAPE": mean_absolute_percentage_error(y_test, y_pred) * 100,
            "Adjusted_R2": 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X_test.shape[1] - 1),
        }
        all_metrics[name] = metrics
        
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            
    return all_metrics, all_preds, best_model_name


# ---------------------------------------------------------------------------
# 7. Price Conversions
# ---------------------------------------------------------------------------
def convert_prices(price_24k_10g: float) -> dict:
    """
    Convert MCX 24K/10g price to:
      - 24K per 1 gram
      - 22K per 1 gram
      - 24K per 1 sovereign (8 g)
      - 22K per 1 sovereign (8 g)
    """
    price_24k_1g = price_24k_10g / 10
    price_22k_1g = price_24k_1g * KARAT_22_FACTOR
    price_24k_1sov = price_24k_1g * SOVEREIGN_GRAMS
    price_22k_1sov = price_22k_1g * SOVEREIGN_GRAMS
    return {
        "24K_1_Gram": round(price_24k_1g, 2),
        "22K_1_Gram": round(price_22k_1g, 2),
        "24K_1_Sovereign": round(price_24k_1sov, 2),
        "22K_1_Sovereign": round(price_22k_1sov, 2),
    }


# ---------------------------------------------------------------------------
# 8. Predict for a User-Specified Date
# ---------------------------------------------------------------------------
def predict_for_date(target_date, raw_df, df, model, scaler):
    """
    Predict gold price for a given date using the trained model.
    Uses the most recent data to construct feature values for the target date.
    """
    import datetime
    target_date = pd.Timestamp(target_date)

    # Use last 30 rows of raw data to build features
    recent = raw_df.tail(30).copy()
    last_row = recent.iloc[-1]
    last_price = last_row["Price"]

    # Calculate daily trend from recent 30 days
    daily_trend = (recent["Price"].iloc[-1] - recent["Price"].iloc[0]) / len(recent)
    days_ahead = (target_date - recent["Date"].iloc[-1]).days

    # Estimate the price using trend
    est_price = last_price + daily_trend * days_ahead
    est_open = est_price * (last_row["Open"] / last_row["Price"])
    est_high = est_price * (last_row["High"] / last_row["Price"])
    est_low = est_price * (last_row["Low"] / last_row["Price"])
    est_volume = recent["Volume"].mean()
    est_chg = daily_trend / last_price * 100

    # Build feature vector
    prices = list(recent["Price"].values) + [est_price]

    features = {
        "Open": est_open,
        "High": est_high,
        "Low": est_low,
        "Volume": est_volume,
        "Chg%": est_chg,
        "Year": target_date.year,
        "Month": target_date.month,
        "DayOfWeek": target_date.dayofweek,
        "DayOfMonth": target_date.day,
        "Quarter": (target_date.month - 1) // 3 + 1,
        "WeekOfYear": target_date.isocalendar()[1],
        "Price_Range": est_high - est_low,
        "Price_Spread": est_open - est_price,
        "HL_Ratio": est_high / est_low if est_low != 0 else 1,
        "Lag_1": prices[-2],
        "Lag_2": prices[-3],
        "Lag_3": prices[-4],
        "Lag_5": prices[-6] if len(prices) >= 6 else prices[0],
        "Lag_7": prices[-8] if len(prices) >= 8 else prices[0],
        "MA_3": np.mean(prices[-3:]),
        "MA_7": np.mean(prices[-7:]),
        "MA_14": np.mean(prices[-14:]),
        "MA_30": np.mean(prices[-30:]),
        "Std_3": np.std(prices[-3:]),
        "Std_7": np.std(prices[-7:]),
        "Std_14": np.std(prices[-14:]),
        "Std_30": np.std(prices[-30:]),
        "Momentum_7": prices[-1] - prices[-7] if len(prices) >= 7 else 0,
        "Momentum_30": prices[-1] - prices[0],
        "ROC_7": ((prices[-1] - prices[-7]) / prices[-7] * 100) if len(prices) >= 7 else 0,
        "ROC_30": ((prices[-1] - prices[0]) / prices[0] * 100) if prices[0] != 0 else 0,
        "Volume_MA_7": recent["Volume"].tail(7).mean(),
    }

    X_input = np.array([[features[col] for col in FEATURE_COLS]])
    X_scaled = scaler.transform(X_input)
    predicted_10g = model.predict(X_scaled)[0]

    return predicted_10g, convert_prices(predicted_10g)


# ---------------------------------------------------------------------------
# 9. Full Pipeline (convenience)
# ---------------------------------------------------------------------------
def run_full_pipeline(test_size=0.2):
    """Run the entire ML pipeline end-to-end."""
    # Step 1: Load & Clean
    raw_df = load_and_clean_data()

    # Step 2: Feature Engineering
    df = engineer_features(raw_df)

    # Step 3: Prepare data
    X_train, X_test, y_train, y_test, scaler = prepare_data(df, test_size=test_size)

    # Step 4: Train multiple models
    models = train_models(X_train, y_train)

    # Step 5: Evaluate all models
    all_metrics, all_preds, best_model_name = evaluate_models(models, X_test, y_test)

    return {
        "raw_df": raw_df,
        "df": df,
        "models": models,
        "scaler": scaler,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "all_preds": all_preds,
        "all_metrics": all_metrics,
        "best_model_name": best_model_name,
        "feature_names": FEATURE_COLS,
    }


# ---------------------------------------------------------------------------
# CLI entry point — run pipeline & print results
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  GOLD PRICE PREDICTION — Multiple Linear Regression")
    print("=" * 60)

    results = run_full_pipeline()

    print(f"\n[DATA] Dataset shape (raw)  : {results['raw_df'].shape}")
    print(f"[DATA] Dataset shape (feat) : {results['df'].shape}")
    print(f"\n[SPLIT] Train samples       : {len(results['y_train'])}")
    print(f"[SPLIT] Test samples        : {len(results['y_test'])}")
    print(f"[FEAT] Number of features   : {len(FEATURE_COLS)}")

    print("\n" + "-" * 40)
    print("  Model Comparison")
    print("-" * 40)
    for name, m in results['all_metrics'].items():
        print(f"  {name:20s} | R2: {m['R2_Score']:.4f} | RMSE: {m['RMSE']:.2f}")

    print(f"\n[BEST MODEL] {results['best_model_name']} was selected as the best.")
    
    best_metrics = results['all_metrics'][results['best_model_name']]
    print("\n" + "-" * 40)
    print(f"  Best Model Metrics ({results['best_model_name']})")
    print("-" * 40)
    for k, v in best_metrics.items():
        print(f"  {k:20s}: {v:>12.4f}")

    print("\n[OK] Pipeline completed successfully!\n")
