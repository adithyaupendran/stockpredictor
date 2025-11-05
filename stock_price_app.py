import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ===============================
# 🎨 Streamlit Page Setup
# ===============================
st.set_page_config(page_title="Stock Price Predictor", layout="wide")

# ===============================
# 💅 Custom CSS (Dark Theme)
# ===============================
st.markdown("""
    <style>
    /* Global background and text */
    .stApp {
        background-color:#121212;
        color: #3660C4;
    }

    /* Title and headers */
    h1, h2, h3 {
        color: #00b4d8;
        font-family: 'Poppins', sans-serif;
        text-align: center;
    }

    /* Buttons */
    .stButton>button {
        background-color: #338E79;
        color: #000000;
        border-radius: 8px;
        font-weight: bold;
        border: none;   
        width: 100%;
        height: 3em;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #0077b6;
        color: white;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1F133F;
    }

    /* Metrics */
    div[data-testid="stMetricValue"] {
        color: #00b4d8;
    }

    /* Table */
    .dataframe {
        background-color: #BAD6EE;
        color: white;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# ===============================
# 🧭 Sidebar Section
# ===============================
st.sidebar.header("⚙️ Settings")

ticker = st.sidebar.selectbox(
    "Select Stock Symbol",
    ["AAPL", "MSFT", "TSLA", "GOOGL", "AMZN", "NVDA"],
    index=0
)

start_date = st.sidebar.date_input("📅 Start Date", pd.to_datetime("2020-01-01"))
end_date = st.sidebar.date_input("📅 End Date", pd.to_datetime("2024-01-01"))



# ===============================
# 🧠 Main Title Section
# ===============================
st.markdown("""
    <div style="background-color:#1c1f26;padding:10px;border-radius:10px;margin-bottom:10px;">
        <h1>📈 Smart Stock Price Predictor</h1>
        <p style="text-align:center;color:#b0b0b0;">Powered by Machine Learning — Predict closing prices using real stock data</p>
    </div>
""", unsafe_allow_html=True)

# ===============================
# 🚀 Fetch Data + Predict
# ===============================
if st.sidebar.button("🚀 Predict Stock Price"):
    with st.spinner("Fetching data and training model..."):
        data = yf.download(ticker, start=start_date, end=end_date)

    if data.empty:
        st.error("❌ No data found. Please check the stock symbol or date range.")
    else:
        # Feature Engineering
        data["MA10"] = data["Close"].rolling(window=10).mean()
        data["MA20"] = data["Close"].rolling(window=20).mean()
        data["Return"] = data["Close"].pct_change()
        data.dropna(inplace=True)

        X = data[["MA10", "MA20", "Return"]]
        y = data["Close"]

        # Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        # Train Model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Evaluation
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        st.markdown("### 📊 Model Performance Metrics")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Mean Squared Error", f"{mse:.2f}")
        with col2:
            st.metric("R² Score", f"{r2:.2f}")

        # Plot
        st.markdown("### 📈 Actual vs Predicted Prices")
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(data.index[-len(y_test):], y_test, label="Actual Price", linewidth=2)
        ax.plot(data.index[-len(y_test):], y_pred, label="Predicted Price", linestyle="dashed")
        ax.set_xlabel("Date")
        ax.set_ylabel("Stock Price ($)")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

        # Next Day Prediction
        next_price = model.predict(X.tail(1))[0]
        st.success(f"📊 Predicted Next Closing Price for **{ticker}**: **${next_price:.2f}**")

        # Data Table
        with st.expander("📋 View Processed Data"):
            st.dataframe(data.tail(10))
else:
    st.info("👈 Select a stock and click **Predict Stock Price** to get started.")
