# ✈️ AirCast — Airline Passenger Forecasting using LSTM

## 📖 Overview

**AirCast** is an end-to-end Deep Learning project that forecasts future airline passenger traffic using **Long Short-Term Memory (LSTM)** networks. The project follows a complete modular machine learning pipeline, starting from data loading and preprocessing to model training, evaluation, future forecasting, visualization, and deployment through an interactive **Streamlit** dashboard.

The application enables users to:

- Explore historical airline passenger trends
- Evaluate model performance using regression metrics
- Generate future passenger forecasts
- Visualize historical and forecasted values interactively
- Download forecast results as CSV

---

# ✨ Features

- ✈️ End-to-end Airline Passenger Forecasting
- 📊 Interactive Streamlit Dashboard
- 🧹 Data Preprocessing & Min-Max Scaling
- 🔄 Sliding Window Sequence Generation
- 🧠 Deep Learning Time-Series Models
  - LSTM
  - GRU (Supported)
  - Simple RNN (Supported)
- 📈 Model Evaluation using
  - Mean Absolute Error (MAE)
  - Mean Squared Error (MSE)
  - Root Mean Squared Error (RMSE)
- 🔮 Forecast Future Passenger Counts
- 📉 Interactive Plotly Visualizations
- 💾 Save Trained Model and Scaler
- 📥 Download Forecast Results as CSV

---

# 📂 Project Structure

```text
AIR_LINE_PASSENGER_FORCASTING/
│
├── assets/
│   └── aeroplane.png
│
├── data/
│   └── airline_passengers.csv
│
├── models/
│   ├── lstm_model.keras
│   └── scaler.pkl
│
├── outputs/
│   ├── metrics.txt
│   ├── future_forecast.csv
│   ├── loss_curve.png
│   ├── actual_vs_predicted.png
│   └── forecast.png
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── sequence_generator.py
│   ├── train_test_split.py
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   ├── forecast.py
│   └── visualization.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/harshithgadwala225-code/AIR_LINE_PASSENGER_FORCASTING.git

cd AIR_LINE_PASSENGER_FORCASTING
```

---

## 2️⃣ Create a Virtual Environment (Optional)

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🚀 Usage

## Train the Model

```bash
python -m src.train
```

This performs:

- Dataset Loading
- Data Preprocessing
- Sequence Generation
- Train-Test Split
- LSTM Model Training
- Saves the trained model

---

## Generate Predictions

```bash
python -m src.predict
```

This loads the trained model and predicts passenger counts on the test dataset.

---

## Evaluate the Model

```bash
python -m src.evaluate
```

Generated metrics:

- MAE
- MSE
- RMSE

Evaluation metrics are automatically saved in:

```text
outputs/metrics.txt
```

---

## Generate Future Forecast

```bash
python -m src.forecast
```

The model forecasts passenger counts for the selected number of future months and saves the results in:

```text
outputs/future_forecast.csv
```

---

## Run the Streamlit Dashboard

```bash
streamlit run app.py
```

Open your browser and visit:

```text
http://localhost:8501
```

---

# 📊 Project Workflow

```text
Airline Passenger Dataset
            │
            ▼
      Data Loading
            │
            ▼
     Data Preprocessing
            │
            ▼
    Min-Max Normalization
            │
            ▼
 Sequence Generation
 (Sliding Window)
            │
            ▼
    Train-Test Split
            │
            ▼
      LSTM Training
            │
            ▼
   Model Evaluation
            │
            ▼
 Future Passenger Forecast
            │
            ▼
 Interactive Streamlit Dashboard
```

---

# 🧠 Model Architecture

```text
Input Layer
      │
      ▼
LSTM (128 Units)
      │
      ▼
Dropout (0.2)
      │
      ▼
Dense (64, ReLU)
      │
      ▼
Output Layer (1)
```

### Optimizer

- Adam

### Loss Function

- Mean Squared Error (MSE)

### Evaluation Metric

- Mean Absolute Error (MAE)

---

# 📊 Streamlit Dashboard

The dashboard provides:

## 🚀 Model Performance

- MAE
- MSE
- RMSE

## 🔍 Exploratory Data Analysis

- Dataset Preview
- Historical Passenger Trend

## 🔮 Forecasting

- Forecast Horizon Slider
- Future Passenger Prediction
- Forecast Table
- Combined Historical & Forecast Graph
- CSV Download

---

# 📈 Evaluation Metrics

The model performance is measured using:

- **MAE (Mean Absolute Error)** – Average prediction error.
- **MSE (Mean Squared Error)** – Penalizes larger prediction errors.
- **RMSE (Root Mean Squared Error)** – Error expressed in the original passenger units.

---

# 🔮 Future Forecasting

The trained LSTM model recursively forecasts future airline passenger counts for up to **24 months**.

Users can:

- Select forecast horizon
- Visualize predicted trends
- Download forecast results

---

# 🛠️ Technologies Used

| Category | Technology |
|----------|------------|
| Language | Python |
| Deep Learning | TensorFlow, Keras |
| Machine Learning | Scikit-Learn |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Web Framework | Streamlit |
| Model Persistence | Joblib |

---

# 🔮 Future Improvements

- Hyperparameter Tuning
- Multivariate Time-Series Forecasting
- Attention-based LSTM
- Transformer Models
- Docker Support
- CI/CD Pipeline
- Cloud Deployment
- Real-time Passenger Forecasting
- Model Monitoring

---

# 🤝 Contributing

Contributions are welcome!

1. Fork the repository

2. Create a feature branch

```bash
git checkout -b feature/new-feature
```

3. Commit your changes

```bash
git commit -m "Added new feature"
```

4. Push to GitHub

```bash
git push origin feature/new-feature
```

5. Open a Pull Request

---

# 📄 License

This project is developed for educational and learning purposes.

---

# 👨‍💻 Author

**Harshith Gadwala**

**B.Tech – Computer Science (Data Science)**

### GitHub

https://github.com/harshithgadwala225-code

### LinkedIn

https://www.linkedin.com/in/harshith-gadwala-7a4946374

---

⭐ **If you found this project useful, consider giving it a star on GitHub!**