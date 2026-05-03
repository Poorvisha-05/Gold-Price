"""
Gold Price Prediction — Streamlit Frontend
Premium dark-themed dashboard with EDA, Model Evaluation & Predictions.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from gold_model import (
    load_and_clean_data, engineer_features, prepare_data,
    train_models, evaluate_models, convert_prices,
    predict_for_date,
    FEATURE_COLS, TARGET_COL, run_full_pipeline,
)
import datetime

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Gold Price Predictor", page_icon="🥇", layout="wide")

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
:root{--gold:#F5A623;--gold-dark:#C48B1A;--bg:#0E1117;--card:#1A1D23;--border:#2D333B;--text:#E6EDF3;--muted:#8B949E}
*{font-family:'Inter',sans-serif}
.stApp{background:var(--bg)}
.metric-card{background:linear-gradient(135deg,#1A1D23 0%,#22262E 100%);border:1px solid var(--border);
  border-radius:16px;padding:24px;text-align:center;transition:transform .2s,box-shadow .2s}
.metric-card:hover{transform:translateY(-4px);box-shadow:0 8px 32px rgba(245,166,35,.15)}
.metric-card h3{color:var(--muted);font-size:.85rem;font-weight:500;margin:0 0 8px;text-transform:uppercase;letter-spacing:1px}
.metric-card p{color:var(--gold);font-size:1.8rem;font-weight:700;margin:0}
.price-card{background:linear-gradient(135deg,#1a1510 0%,#2a1f10 100%);border:1px solid #3d2e14;
  border-radius:16px;padding:20px;text-align:center}
.price-card h4{color:var(--muted);font-size:.8rem;margin:0 0 6px;text-transform:uppercase;letter-spacing:1px}
.price-card .price{color:#F5A623;font-size:1.6rem;font-weight:800;margin:0}
.price-card .sub{color:var(--muted);font-size:.75rem;margin:4px 0 0}
.hero{text-align:center;padding:30px 0 10px}
.hero h1{font-size:2.5rem;font-weight:800;background:linear-gradient(135deg,#F5A623,#FFD700,#F5A623);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0}
.hero p{color:var(--muted);font-size:1.1rem;margin:8px 0 0}
.section-title{color:var(--text);font-size:1.4rem;font-weight:700;margin:30px 0 15px;
  padding-bottom:8px;border-bottom:2px solid var(--gold)}
div[data-testid="stSidebar"]{background:linear-gradient(180deg,#12151A 0%,#1A1D23 100%)}
div[data-testid="stSidebar"] .stRadio label{color:var(--text)!important}
</style>
""", unsafe_allow_html=True)

# ── Cache pipeline ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Training model & crunching numbers...")
def get_results():
    return run_full_pipeline()

results = get_results()
results = get_results()
raw_df = results["raw_df"]
df = results["df"]
y_test = results["y_test"]

all_models = results["models"]
all_preds = results["all_preds"]
all_metrics = results["all_metrics"]
best_model_name = results["best_model_name"]

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🥇 Navigation")
    page = st.radio("Go to", ["📊 Dashboard", "🔍 EDA", "🤖 Model Evaluation", "💰 Predictions", "🔮 Sample Prediction"], label_visibility="collapsed")
    
    st.markdown("---")
    st.markdown("## ⚙️ Settings")
    model_options = ["★ Auto (Best Model)"] + list(all_models.keys())
    selected_option = st.selectbox("Select Model", model_options)
    
    if selected_option == "★ Auto (Best Model)":
        active_model_name = best_model_name
    else:
        active_model_name = selected_option
        
    st.markdown("---")
    st.markdown("**Dataset Info**")
    st.markdown(f"- Rows: `{len(raw_df):,}`")
    st.markdown(f"- Features: `{len(FEATURE_COLS)}`")
    st.markdown(f"- Date Range: `{raw_df['Date'].min().strftime('%Y-%m-%d')}` to `{raw_df['Date'].max().strftime('%Y-%m-%d')}`")
    st.markdown("---")
    st.caption(f"Active Model: {active_model_name}")

# Set active variables for the rest of the app
model = all_models[active_model_name]
y_pred = all_preds[active_model_name]
metrics = all_metrics[active_model_name]

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.markdown('<div class="hero"><h1>Gold Price Prediction</h1><p>Predicting Indian Market (MCX) Gold Rates</p></div>', unsafe_allow_html=True)

    # Key Metrics Row
    latest = raw_df.iloc[-1]
    prev = raw_df.iloc[-2]
    chg = ((latest["Price"] - prev["Price"]) / prev["Price"]) * 100
    cols = st.columns(4)
    cards = [
        ("Latest Price (10g)", f"₹{latest['Price']:,.0f}"),
        ("Daily Change", f"{chg:+.2f}%"),
        ("Model R² Score", f"{metrics['R2_Score']:.4f}"),
        ("Model RMSE", f"₹{metrics['RMSE']:,.2f}"),
    ]
    for col, (title, val) in zip(cols, cards):
        col.markdown(f'<div class="metric-card"><h3>{title}</h3><p>{val}</p></div>', unsafe_allow_html=True)

    st.markdown("")

    # Price History Chart
    st.markdown('<div class="section-title">Historical Gold Price Trend</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=raw_df["Date"], y=raw_df["Price"], mode="lines",
        line=dict(color="#F5A623", width=2), fill="tozeroy",
        fillcolor="rgba(245,166,35,0.08)", name="Price (24K/10g)"))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        xaxis_title="Date", yaxis_title="Price (INR per 10g)", height=450,
        margin=dict(l=20, r=20, t=30, b=20), font=dict(family="Inter"))
    st.plotly_chart(fig, use_container_width=True)

    # Current Gold Rates
    st.markdown('<div class="section-title">Current Gold Rates (INR)</div>', unsafe_allow_html=True)
    conv = convert_prices(latest["Price"])
    cols = st.columns(4)
    rate_cards = [
        ("24 Karat — 1 Gram", conv["24K_1_Gram"]),
        ("22 Karat — 1 Gram", conv["22K_1_Gram"]),
        ("24 Karat — 1 Sovereign", conv["24K_1_Sovereign"]),
        ("22 Karat — 1 Sovereign", conv["22K_1_Sovereign"]),
    ]
    for col, (label, price) in zip(cols, rate_cards):
        col.markdown(f'<div class="price-card"><h4>{label}</h4><p class="price">₹{price:,.2f}</p><p class="sub">Based on latest MCX data</p></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 EDA":
    st.markdown('<div class="hero"><h1>Exploratory Data Analysis</h1><p>Understanding the gold price dataset</p></div>', unsafe_allow_html=True)

    # Dataset Preview
    st.markdown('<div class="section-title">Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(raw_df.head(20), use_container_width=True)

    # Descriptive Stats
    st.markdown('<div class="section-title">Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(raw_df.describe().round(2), use_container_width=True)

    col1, col2 = st.columns(2)

    # Distribution
    with col1:
        st.markdown('<div class="section-title">Price Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(raw_df, x="Price", nbins=50, color_discrete_sequence=["#F5A623"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
            height=400, margin=dict(l=20,r=20,t=30,b=20))
        st.plotly_chart(fig, use_container_width=True)

    # Box plot
    with col2:
        st.markdown('<div class="section-title">Yearly Price Box Plot</div>', unsafe_allow_html=True)
        temp = raw_df.copy()
        temp["Year"] = temp["Date"].dt.year
        fig = px.box(temp, x="Year", y="Price", color_discrete_sequence=["#F5A623"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
            height=400, margin=dict(l=20,r=20,t=30,b=20))
        st.plotly_chart(fig, use_container_width=True)

    # Correlation Heatmap
    st.markdown('<div class="section-title">Correlation Heatmap</div>', unsafe_allow_html=True)
    corr_cols = ["Price","Open","High","Low","Volume","Chg%"]
    corr = raw_df[corr_cols].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="YlOrBr", aspect="auto")
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        height=500, margin=dict(l=20,r=20,t=30,b=20))
    st.plotly_chart(fig, use_container_width=True)

    # Volume vs Price
    st.markdown('<div class="section-title">Volume vs Price Over Time</div>', unsafe_allow_html=True)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=raw_df["Date"], y=raw_df["Price"], name="Price", line=dict(color="#F5A623", width=2)), secondary_y=False)
    fig.add_trace(go.Bar(x=raw_df["Date"], y=raw_df["Volume"], name="Volume", marker_color="rgba(100,149,237,0.3)"), secondary_y=True)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        height=400, margin=dict(l=20,r=20,t=30,b=20))
    fig.update_yaxes(title_text="Price (INR)", secondary_y=False)
    fig.update_yaxes(title_text="Volume", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

    # Missing Values
    st.markdown('<div class="section-title">Missing Values</div>', unsafe_allow_html=True)
    missing = raw_df.isnull().sum().reset_index()
    missing.columns = ["Column", "Missing Count"]
    st.dataframe(missing, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: MODEL EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Evaluation":
    st.markdown(f'<div class="hero"><h1>Model Evaluation</h1><p>Performance metrics for <b>{active_model_name}</b></p></div>', unsafe_allow_html=True)
    
    # Model Comparison Table
    st.markdown('<div class="section-title">Model Comparison</div>', unsafe_allow_html=True)
    comp_df = pd.DataFrame([
        {"Model": name, "R² Score": m["R2_Score"], "RMSE": m["RMSE"], "MAE": m["MAE"], "MAPE (%)": m["MAPE"]}
        for name, m in all_metrics.items()
    ]).sort_values("R² Score", ascending=False).reset_index(drop=True)
    
    st.dataframe(comp_df.style.highlight_max(subset=["R² Score"], color="#2c5a2c")
                 .highlight_min(subset=["RMSE", "MAE", "MAPE (%)"], color="#2c5a2c"), 
                 use_container_width=True)
    
    st.info(f"The best performing model is **{best_model_name}**. Use the sidebar to switch the active model if desired.")

    # Metrics cards
    st.markdown('<div class="section-title">Evaluation Metrics</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    metric_list = [
        ("R² Score", f"{metrics['R2_Score']:.6f}", "Variance explained by model"),
        ("Adjusted R²", f"{metrics['Adjusted_R2']:.6f}", "R² adjusted for features"),
        ("MAPE", f"{metrics['MAPE']:.4f}%", "Mean Absolute % Error"),
        ("MAE", f"₹{metrics['MAE']:,.4f}", "Mean Absolute Error"),
        ("RMSE", f"₹{metrics['RMSE']:,.4f}", "Root Mean Squared Error"),
        ("MSE", f"₹{metrics['MSE']:,.4f}", "Mean Squared Error"),
    ]
    for i, (title, val, desc) in enumerate(metric_list):
        with cols[i % 3]:
            st.markdown(f'<div class="metric-card"><h3>{title}</h3><p>{val}</p><span style="color:var(--muted);font-size:.75rem">{desc}</span></div>', unsafe_allow_html=True)
            st.markdown("")

    # Actual vs Predicted
    st.markdown('<div class="section-title">Actual vs Predicted Prices</div>', unsafe_allow_html=True)
    test_dates = df["Date"].iloc[-len(y_test):].values
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=test_dates, y=y_test, mode="lines", name="Actual", line=dict(color="#F5A623", width=2)))
    fig.add_trace(go.Scatter(x=test_dates, y=y_pred, mode="lines", name="Predicted", line=dict(color="#00D4AA", width=2, dash="dot")))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        height=450, margin=dict(l=20,r=20,t=30,b=20), legend=dict(orientation="h", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    # Scatter: Actual vs Predicted
    with col1:
        st.markdown('<div class="section-title">Prediction Scatter Plot</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y_test, y=y_pred, mode="markers",
            marker=dict(color="#F5A623", size=5, opacity=0.6), name="Predictions"))
        min_v, max_v = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
        fig.add_trace(go.Scatter(x=[min_v, max_v], y=[min_v, max_v], mode="lines",
            line=dict(color="red", dash="dash"), name="Perfect Fit"))
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
            xaxis_title="Actual", yaxis_title="Predicted", height=400, margin=dict(l=20,r=20,t=30,b=20))
        st.plotly_chart(fig, use_container_width=True)

    # Residuals
    with col2:
        st.markdown('<div class="section-title">Residuals Distribution</div>', unsafe_allow_html=True)
        residuals = y_test - y_pred
        fig = px.histogram(x=residuals, nbins=50, color_discrete_sequence=["#F5A623"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
            xaxis_title="Residual", yaxis_title="Count", height=400, margin=dict(l=20,r=20,t=30,b=20))
        st.plotly_chart(fig, use_container_width=True)

    # Feature Importance (if available)
    if hasattr(model, "coef_"):
        st.markdown('<div class="section-title">Feature Importance (Regression Coefficients)</div>', unsafe_allow_html=True)
        coef_df = pd.DataFrame({"Feature": FEATURE_COLS, "Importance": model.coef_})
    elif hasattr(model, "feature_importances_"):
        st.markdown('<div class="section-title">Feature Importance</div>', unsafe_allow_html=True)
        coef_df = pd.DataFrame({"Feature": FEATURE_COLS, "Importance": model.feature_importances_})
    else:
        coef_df = None

    if coef_df is not None:
        coef_df["Abs_Importance"] = coef_df["Importance"].abs()
        coef_df = coef_df.sort_values("Abs_Importance", ascending=True).tail(15)
        fig = px.bar(coef_df, x="Importance", y="Feature", orientation="h", color="Importance",
            color_continuous_scale="YlOrBr")
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
            height=500, margin=dict(l=20,r=20,t=30,b=20))
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: PREDICTIONS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💰 Predictions":
    st.markdown('<div class="hero"><h1>Gold Price Predictions</h1><p>22K & 24K rates for 1 Gram and 1 Sovereign</p></div>', unsafe_allow_html=True)

    # Latest prediction
    st.markdown('<div class="section-title">Latest Model Prediction</div>', unsafe_allow_html=True)
    pred_10g = y_pred[-1]
    actual_10g = y_test[-1]
    conv_pred = convert_prices(pred_10g)
    conv_actual = convert_prices(actual_10g)

    st.markdown(f"**Predicted 24K/10g:** ₹{pred_10g:,.2f} &nbsp;|&nbsp; **Actual 24K/10g:** ₹{actual_10g:,.2f}")

    # Predicted rates table
    cols = st.columns(4)
    pred_cards = [
        ("24K — 1 Gram", conv_pred["24K_1_Gram"], conv_actual["24K_1_Gram"]),
        ("22K — 1 Gram", conv_pred["22K_1_Gram"], conv_actual["22K_1_Gram"]),
        ("24K — 1 Sovereign (8g)", conv_pred["24K_1_Sovereign"], conv_actual["24K_1_Sovereign"]),
        ("22K — 1 Sovereign (8g)", conv_pred["22K_1_Sovereign"], conv_actual["22K_1_Sovereign"]),
    ]
    for col, (label, pred_v, act_v) in zip(cols, pred_cards):
        diff = pred_v - act_v
        col.markdown(f'<div class="price-card"><h4>{label}</h4><p class="price">₹{pred_v:,.2f}</p><p class="sub">Actual: ₹{act_v:,.2f} | Diff: ₹{diff:+,.2f}</p></div>', unsafe_allow_html=True)

    st.markdown("")

    # Full Predictions Table
    st.markdown('<div class="section-title">All Test Predictions — Gold Rates</div>', unsafe_allow_html=True)
    test_dates = df["Date"].iloc[-len(y_test):].reset_index(drop=True)
    pred_table = pd.DataFrame({
        "Date": test_dates,
        "Actual_24K_10g": y_test,
        "Predicted_24K_10g": np.round(y_pred, 2),
    })
    pred_table["24K_1g"] = np.round(pred_table["Predicted_24K_10g"] / 10, 2)
    pred_table["22K_1g"] = np.round(pred_table["24K_1g"] * (22/24), 2)
    pred_table["24K_1_Sovereign"] = np.round(pred_table["24K_1g"] * 8, 2)
    pred_table["22K_1_Sovereign"] = np.round(pred_table["22K_1g"] * 8, 2)
    pred_table["Error"] = np.round(pred_table["Actual_24K_10g"] - pred_table["Predicted_24K_10g"], 2)
    st.dataframe(pred_table.style.format({"Actual_24K_10g": "₹{:,.2f}", "Predicted_24K_10g": "₹{:,.2f}",
        "24K_1g": "₹{:,.2f}", "22K_1g": "₹{:,.2f}", "24K_1_Sovereign": "₹{:,.2f}",
        "22K_1_Sovereign": "₹{:,.2f}", "Error": "₹{:,.2f}"}), use_container_width=True, height=500)

    # Download
    csv = pred_table.to_csv(index=False)
    st.download_button("📥 Download Predictions CSV", csv, "gold_predictions.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5: SAMPLE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Sample Prediction":
    st.markdown('<div class="hero"><h1>Sample Prediction</h1><p>Enter a date to predict gold prices</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Select a Date</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        selected_date = st.date_input(
            "Pick a date for prediction",
            value=datetime.date.today() + datetime.timedelta(days=1),
            min_value=datetime.date(2014, 1, 1),
            max_value=datetime.date(2027, 12, 31),
        )
        predict_btn = st.button("🔮 Predict Gold Price", use_container_width=True, type="primary")

    if predict_btn:
        with st.spinner("Predicting..."):
            pred_10g, conv = predict_for_date(selected_date, raw_df, df, model, results["scaler"])

        st.markdown(f'<div class="section-title">Predicted Prices for {selected_date.strftime("%d %B %Y")}</div>', unsafe_allow_html=True)

        # 24K/10g card
        st.markdown(f'<div class="metric-card" style="margin-bottom:20px"><h3>24 Karat — Per 10 Grams (MCX)</h3><p>₹{pred_10g:,.2f}</p></div>', unsafe_allow_html=True)

        # 4 rate cards
        cols = st.columns(4)
        labels = ["24K — 1 Gram", "22K — 1 Gram", "24K — 1 Sovereign (8g)", "22K — 1 Sovereign (8g)"]
        keys = ["24K_1_Gram", "22K_1_Gram", "24K_1_Sovereign", "22K_1_Sovereign"]
        for col, label, key in zip(cols, labels, keys):
            col.markdown(f'<div class="price-card"><h4>{label}</h4><p class="price">₹{conv[key]:,.2f}</p></div>', unsafe_allow_html=True)

        st.markdown("")

        # Summary table
        st.markdown('<div class="section-title">Summary Table</div>', unsafe_allow_html=True)
        summary = pd.DataFrame({
            "Karat": ["24K", "24K", "22K", "22K"],
            "Weight": ["1 Gram", "1 Sovereign (8g)", "1 Gram", "1 Sovereign (8g)"],
            "Predicted Price (INR)": [
                f"₹{conv['24K_1_Gram']:,.2f}",
                f"₹{conv['24K_1_Sovereign']:,.2f}",
                f"₹{conv['22K_1_Gram']:,.2f}",
                f"₹{conv['22K_1_Sovereign']:,.2f}",
            ],
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

        st.info(f"Note: Prediction is based on trend extrapolation from the latest available data ({raw_df['Date'].max().strftime('%Y-%m-%d')}).")
