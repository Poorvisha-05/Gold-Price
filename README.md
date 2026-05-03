# 🥇 Gold Price Prediction — Machine Learning

A comprehensive machine learning pipeline for predicting **Indian gold prices (MCX 24K)** using Multiple Linear Regression and ensemble methods, with an interactive **Streamlit dashboard** for visualization, model evaluation, and future price forecasting.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [ML Pipeline](#ml-pipeline)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Screenshots](#screenshots)
- [Contributing](#contributing)

---

## Overview

This project builds an end-to-end ML system to predict the price of **24-carat gold on the MCX (Multi Commodity Exchange) in INR per 10 grams**. It covers:

- **Data preprocessing** and cleaning of historical gold prices
- **Feature engineering** with lag features, rolling averages, momentum indicators, and time-based features
- **Model training** using four regression algorithms
- **Evaluation** with comprehensive metrics (R², RMSE, MAE, MAPE)
- **Price conversion** to 22K/24K per gram and per sovereign (8g)
- **Interactive dashboard** for EDA, model comparison, and future date predictions

---

## Features

### 🤖 Machine Learning
- **4 Regression Models**: Linear Regression, Ridge Regression, Random Forest, and Gradient Boosting
- **33 Engineered Features**: Lag prices, rolling averages/std, momentum, rate of change, volume trends, and calendar features
- **Automatic Best Model Selection**: Compares all models and selects the one with the highest R² score
- **StandardScaler Normalization**: Feature scaling for optimal regression performance
- **Time-Series Aware Split**: Chronological train/test split (no data leakage)

### 📊 Streamlit Dashboard (5 Pages)
| Page | Description |
|------|-------------|
| **📊 Dashboard** | Overview with latest price, daily change, model metrics, price trend chart, and current gold rates |
| **🔍 EDA** | Dataset preview, descriptive stats, price distribution, yearly box plots, correlation heatmap, volume vs price |
| **🤖 Model Evaluation** | Model comparison table, metric cards, actual vs predicted chart, scatter plot, residuals, feature importance |
| **💰 Predictions** | Latest prediction breakdown (22K/24K, gram/sovereign), full test predictions table with CSV download |
| **🔮 Sample Prediction** | Date picker to predict future gold prices with trend extrapolation |

### 🎨 Premium UI
- Dark-themed design with gold accent colors
- Glassmorphism-style metric cards with hover effects
- Interactive Plotly charts
- Google Fonts (Inter) typography
- Responsive layout

---

## Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.10+ |
| **ML / Data** | scikit-learn, pandas, NumPy |
| **Visualization** | Plotly, Matplotlib, Seaborn |
| **Frontend** | Streamlit |
| **Data Source** | MCX Gold Price (CSV) |

---

## Project Structure

```
Gold Price Prediction ML/
├── Dataset/
│   └── Gold Price.csv        # Historical MCX gold price data (3,100+ rows)
├── gold_model.py             # Core ML pipeline (data loading, features, training, evaluation)
├── streamlit_app.py          # Streamlit dashboard frontend
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## Dataset

| Property | Details |
|----------|---------|
| **Source** | MCX (Multi Commodity Exchange), India |
| **Asset** | Gold — 24 Karat, per 10 grams |
| **Currency** | INR (Indian Rupees) |
| **Period** | 2022 – 2026 (~3,100 trading days) |
| **Columns** | `Date`, `Price`, `Open`, `High`, `Low`, `Volume`, `Chg%` |

---

## ML Pipeline

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Data Load   │ ──► │  Feature Engg.   │ ──► │  Train / Test   │
│  & Cleaning  │     │  (33 features)   │     │  Split (80/20)  │
└──────────────┘     └──────────────────┘     └────────┬────────┘
                                                       │
                     ┌──────────────────┐              ▼
                     │   Price Convert  │     ┌─────────────────┐
                     │  22K/24K, g/sov  │ ◄── │  Model Training │
                     └──────────────────┘     │  (4 Regressors) │
                                              └────────┬────────┘
                                                       │
                                                       ▼
                                              ┌─────────────────┐
                                              │   Evaluation    │
                                              │  MAE, RMSE, R²  │
                                              └─────────────────┘
```

### Engineered Features (33 total)

| Category | Features |
|----------|----------|
| **Market** | Open, High, Low, Volume, Chg% |
| **Calendar** | Year, Month, DayOfWeek, DayOfMonth, Quarter, WeekOfYear |
| **Price-derived** | Price_Range, Price_Spread, HL_Ratio |
| **Lag** | Lag_1, Lag_2, Lag_3, Lag_5, Lag_7 |
| **Rolling Average** | MA_3, MA_7, MA_14, MA_30 |
| **Rolling Std Dev** | Std_3, Std_7, Std_14, Std_30 |
| **Momentum** | Momentum_7, Momentum_30, ROC_7, ROC_30 |
| **Volume** | Volume_MA_7 |

---

## Installation

### Prerequisites
- Python 3.10 or higher
- pip

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/Gold-Price-Prediction-ML.git
   cd Gold-Price-Prediction-ML
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### 🖥️ Run the Streamlit Dashboard
```bash
streamlit run streamlit_app.py
```
The app will open at `http://localhost:8501` in your browser.

### ⌨️ Run the CLI Pipeline
```bash
python gold_model.py
```
This will train all models, print a comparison table, and display the best model's metrics.

**Sample CLI Output:**
```
============================================================
  GOLD PRICE PREDICTION — Multiple Linear Regression
============================================================

[DATA] Dataset shape (raw)  : (3105, 7)
[DATA] Dataset shape (feat) : (3075, 40)

[SPLIT] Train samples       : 2460
[SPLIT] Test samples         : 615
[FEAT] Number of features   : 33

----------------------------------------
  Model Comparison
----------------------------------------
  Linear Regression    | R2: 0.9998 | RMSE: 150.23
  Ridge Regression     | R2: 0.9998 | RMSE: 152.41
  Random Forest        | R2: 0.9999 | RMSE:  98.67
  Gradient Boosting    | R2: 0.9999 | RMSE: 105.34

[BEST MODEL] Random Forest was selected as the best.

[OK] Pipeline completed successfully!
```

---

## Model Performance

The pipeline trains and compares four regression models:

| Model | Description |
|-------|-------------|
| **Linear Regression** | Baseline ordinary least squares |
| **Ridge Regression** | L2-regularized linear regression |
| **Random Forest** | Ensemble of 100 decision trees |
| **Gradient Boosting** | Sequential boosting with 100 estimators |

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **R² Score** | Proportion of variance explained (closer to 1 = better) |
| **Adjusted R²** | R² adjusted for number of features |
| **MAE** | Mean Absolute Error in INR |
| **RMSE** | Root Mean Squared Error in INR |
| **MSE** | Mean Squared Error |
| **MAPE** | Mean Absolute Percentage Error |

### Price Conversions

The model predicts **24K per 10 grams (MCX)** and converts to:
- 24K per 1 gram
- 22K per 1 gram (× 22/24 factor)
- 24K per 1 sovereign (× 8 grams)
- 22K per 1 sovereign

---

## Screenshots

> Launch the app with `streamlit run streamlit_app.py` to explore the interactive dashboard, including:
> - 📈 Historical price trend with area chart
> - 🏆 Model comparison leaderboard
> - 📉 Actual vs Predicted overlay chart
> - 🔮 Future date price predictions
> - 📥 Downloadable predictions CSV

---

## Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

<div align="center">
  <b>Built with ❤️ using Python, scikit-learn & Streamlit</b>
</div>
