from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
import yfinance as yf
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime, timedelta

# Use non-interactive backend for Flask
matplotlib.use('Agg')

app = Flask(__name__)

# ------------------- Load Model -------------------
try:
    model = load_model("model.keras")
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None


# ------------------- Helper Function -------------------
def plot_to_html(fig):
    """Convert Matplotlib figure to base64 string for HTML display."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    data = base64.b64encode(buf.getbuffer()).decode("ascii")
    buf.close()
    plt.close(fig)
    return f"data:image/png;base64,{data}"


# ------------------- Home Route -------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        stock = request.form.get("stock").upper().strip()
        no_of_days = int(request.form.get("no_of_days", 10))
        volatility = request.form.get("volatility", "medium")
        return redirect(url_for("predict", stock=stock, no_of_days=no_of_days, volatility=volatility))
    return render_template("index.html")


# ------------------- Prediction Route -------------------
@app.route("/predict")
def predict():
    if model is None:
        return "Model not loaded. Please check your model file."

    stock = request.args.get("stock", "BTC-USD").upper().strip()
    if stock in ["BTC", "BITCOIN"]:
        stock = "BTC-USD"

    no_of_days = int(request.args.get("no_of_days", 10))
    volatility = request.args.get("volatility", "medium")

    # ---------- Fetch Stock Data ----------
    end = datetime.now()
    start = datetime(end.year - 10, end.month, end.day)
    stock_data = yf.download(stock, start, end)

    if stock_data.empty:
        return render_template("result.html", error="Invalid stock ticker or no data available.")

    closing_data = stock_data[['Close']]
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(closing_data)

    # ---------- Prepare Data for Model ----------
    x_data, y_data = [], []
    for i in range(100, len(scaled_data)):
        x_data.append(scaled_data[i - 100:i])
        y_data.append(scaled_data[i])

    x_data, y_data = np.array(x_data), np.array(y_data)

    if len(x_data) == 0:
        return "Error: Not enough data to create prediction sequences."

    # ---------- Model Prediction ----------
    predictions = model.predict(x_data)
    inv_predictions = scaler.inverse_transform(predictions)
    inv_y_test = scaler.inverse_transform(y_data)

    # ---------- Plot 1: Original Prices ----------
    fig1 = plt.figure(figsize=(14, 6))
    plt.plot(stock_data['Close'], color='blue', label='Close Price')
    plt.title(f"{stock} - Closing Prices Over Time")
    plt.xlabel("Date")
    plt.ylabel("Close Price (USD)")
    plt.legend()
    original_plot = plot_to_html(fig1)

    # ---------- Plot 2: Actual vs Predicted ----------
    plotting_data = pd.DataFrame({
        'Actual Test Data': inv_y_test.flatten(),
        'Predicted Test Data': inv_predictions.flatten()
    }, index=closing_data.index[100:])

    fig2 = plt.figure(figsize=(14, 6))
    plt.plot(plotting_data['Actual Test Data'], label="Actual Test Data", color="blue")
    plt.plot(plotting_data['Predicted Test Data'], label="Predicted Test Data", color="orange", linestyle="--")
    plt.legend()
    plt.title(f"{stock} - Actual vs Predicted Prices")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    predicted_plot = plot_to_html(fig2)

    # ---------- Future Forecast ----------
    last_100 = closing_data.tail(100)
    simulated_scaled = scaler.transform(last_100).reshape(1, -1, 1)

    future_predictions = []
    prev_price = float(closing_data['Close'].iloc[-1])

    # Volatility factor adjustment
    if volatility == "low":
        vol_factor = 0.3
    elif volatility == "high":
        vol_factor = 1.0
    else:
        vol_factor = 0.6  # medium

    for _ in range(no_of_days):
        next_day_scaled = model.predict(simulated_scaled)
        model_price = float(scaler.inverse_transform(next_day_scaled)[0][0])

        recent_mean = float(np.mean(closing_data['Close'].tail(20)))
        recent_vol = float(np.std(closing_data['Close'].pct_change().dropna().values[-30:]))

        drift = (model_price - prev_price) * np.random.uniform(0.5, 1.2)
        mean_reversion = (recent_mean - prev_price) * np.random.uniform(0.2, 0.6)
        noise = np.random.normal(0, recent_vol * prev_price * vol_factor)

        next_day_price = prev_price + drift + mean_reversion + noise
        next_day_price = float(max(float(next_day_price), float(prev_price) * 0.8))  # ✅ FIXED
        next_day_price = float(next_day_price)

        future_predictions.append(next_day_price)

        # Update input window
        new_scaled = scaler.transform(np.array([[next_day_price]]))
        simulated_scaled = np.append(simulated_scaled[:, 1:, :], new_scaled.reshape(1, 1, 1), axis=1)
        prev_price = next_day_price

    # ---------- Future Dates ----------
    start_date = datetime.now()
    future_dates = [start_date + timedelta(days=i) for i in range(1, no_of_days + 1)]

    # ---------- Plot 3: Future Predictions ----------
    fig3 = plt.figure(figsize=(14, 6))

    # Recent prices
    plt.plot(closing_data.tail(20).index, closing_data['Close'].tail(20),
             color='blue', label="Recent Prices")

    # Predicted prices
    plt.plot(future_dates, future_predictions, marker='o', color='purple', label="Predicted Future Prices")

    # ✅ Add ±5% confidence shading
    future_predictions = np.array(future_predictions)
    lower_band = future_predictions * 0.95
    upper_band = future_predictions * 1.05
    plt.fill_between(future_dates, lower_band, upper_band, color='purple', alpha=0.15, label="Confidence Range (±5%)")

    plt.title(f"{stock} - Future Price Predictions ({no_of_days} Days Ahead, {volatility.capitalize()} Volatility)")
    plt.xlabel("Date")
    plt.ylabel("Predicted Close Price (USD)")
    plt.gcf().autofmt_xdate()
    plt.legend()
    plt.grid(alpha=0.3)
    future_plot = plot_to_html(fig3)

    # ---------- Render Results ----------
    return render_template(
        "result.html",
        stock=stock,
        original_plot=original_plot,
        predicted_plot=predicted_plot,
        future_plot=future_plot,
        future_predictions=zip(
            [d.strftime("%b %d, %Y") for d in future_dates],
            future_predictions
        ),
        volatility=volatility
    )


# ------------------- Run Flask App -------------------
if __name__ == "__main__":
    app.run(debug=True, port=5039)


