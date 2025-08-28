# 📈 Stock Price Prediction with LSTM

## 📌 Project Overview
This repository applies a **Long Short-Term Memory (LSTM)** model for **time-series forecasting** on stock prices.  
It demonstrates an end-to-end pipeline: **data ingestion, exploratory analysis, preprocessing, sequence modeling, and evaluation**.

The aim is to forecast the **next-day closing price** using the last 60 trading days.

---

## 🗂 Dataset
- **Source:** Yahoo Finance via the `yfinance` API  
- **Tickers Used in EDA:**  
  - AAPL (Apple)  
  - AMZN (Amazon)  
  - MSFT (Microsoft)  
  - GOOG (Google)  
- **Training Example:** Apple (AAPL) from 2012 to present  
- **Split:** 95% train, 5% test  

---

## 🔎 Exploratory Data Analysis
Performed for each ticker:
- **Closing Price Trends**  
- **Moving Averages (10/20/50-day)**  
- **Trading Volume**  
- **Daily Returns** (line plots, histograms)  
- **Correlation Analysis** (heatmaps, pairplots)  
- **Risk vs Return Analysis** (mean vs volatility scatter)  

---

## 🧱 Data Preparation
- Converted series to supervised format:  
  - Input = previous 60 days  
  - Target = next-day close  
- Scaled data using **StandardScaler**  
- Train/Test shapes:  
  - `X_train`: (samples, 60, 1)  
  - `y_train`: (samples,)  

---

## 🧠 LSTM Model

### Architecture
```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

model = Sequential()
model.add(LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], 1)))
model.add(LSTM(64, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))
model.compile(optimizer="adam", loss="mse")
```

---

### 🏋️ Model Training
- **Optimizer:** Adam  
- **Loss Function:** Mean Squared Error (MSE)  
- **Batch Size:** 3  
- **Epochs:** 5  

Training log (Apple example):  
```
Epoch 1/5 - loss: 0.0147  
Epoch 2/5 - loss: 0.0024  
Epoch 3/5 - loss: 0.0019  
Epoch 4/5 - loss: 0.0019  
Epoch 5/5 - loss: 0.0013  
```

---

### 📈 Model Evaluation
- Predictions generated on unseen test data (last 5% split).  
- Performance metric: **Root Mean Squared Error (RMSE)**  
- Achieved **RMSE: 3.89 USD** on Apple stock.  

---

### 📊 Visualization of Predictions
The model’s predictions vs actual closing prices:

- **Blue:** Training Data  
- **Green:** Validation Data (actual)  
- **Orange:** Predicted Closing Prices  

Example (Apple):  
*(Insert plot here)*

---

## ✅ Key Insights
- The LSTM captured general stock price trends and produced predictions close to actual values.  
- Low RMSE suggests strong predictive capability for short-term forecasts.  
- Demonstrates LSTM’s ability to handle sequential dependencies in stock data.  

---

## 🚀 How to Run

Clone the repository:
```bash
git clone https://github.com/EdddTri/Stock_Price_LSTM.git
cd Stock_Price_LSTM
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Dependencies include:  
`numpy, pandas, matplotlib, seaborn, scikit-learn, tensorflow, yfinance`

Run the notebook:
```bash
jupyter notebook Stock_LTSM.ipynb
```

---

## 🔮 Future Improvements
- Tune hyperparameters (epochs, learning rate, sequence length).  
- Add **Dropout & Regularization** to reduce overfitting.  
- Experiment with **GRU** or **Transformer** models.  
- Expand to **multi-feature input** (volume, indicators, news sentiment).  
