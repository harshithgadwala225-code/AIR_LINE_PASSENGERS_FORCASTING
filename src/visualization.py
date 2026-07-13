# ------
# Creates visualizations such as passenger trends,
# training loss, actual vs predicted values,
# and future forecasts.
# ------


# Visualizations
# Graph plotting
 
"""
====================================================
Module : visualization.py
Project: Airline Passenger Forecasting
Purpose: Visualize Model Performance
====================================================
"""
 
import matplotlib.pyplot as plt
import os

from src.forecast import Forecaster
from src.predict import Predictor

 
class Visualizer:
 
    """
    Visualize the model performance.
    """
 
    def __init__(self):
        os.makedirs("outputs", exist_ok=True)
 
    def plot_training_loss(self, history):
        """
        Plot Training Loss and Validation Loss.
        """
 
        plt.figure(figsize=(10,5))
 
        plt.plot(
            history.history["loss"],
            label="Training Loss"
        )
 
        plt.plot(
            history.history["val_loss"],
            label="Validation Loss"
        )
 
        plt.title("Training Loss vs Validation Loss")
 
        plt.xlabel("Epoch")
 
        plt.ylabel("Loss")
 
        plt.legend()
 
        plt.grid(True)

        plt.tight_layout()
 
        plt.savefig("outputs/loss_curve.png")
 
        plt.show()

        print("Training Loss Graph Saved Successfully.")

        return plt.gcf()
 

    def plot_predictions(self, actual, predicted):
        """
        Plot Actual vs Predicted Passenger Counts.
        """
 
        plt.figure(figsize=(12,6))
 
        plt.plot(
            actual,
            label="Actual",
            linewidth=2
        )
 
        plt.plot(
            predicted,
            label="Predicted",
            linewidth=2
        )
 
        plt.title("Actual vs Predicted Passenger Count")
 
        plt.xlabel("Time")
 
        plt.ylabel("Passengers")
 
        plt.legend()
 
        plt.grid(True)
 
        plt.savefig("outputs/actual_vs_predicted.png")
 
        plt.show()
 
        return plt.gcf()
 
    def plot_future_forecast(self, future_values):
        """
        Plot Future Forecast.
        """
 
        plt.figure(figsize=(12,6))
 
        months = range(1, len(future_values) + 1)

        plt.plot(
            months,
            future_values,
            marker="o",
            linewidth=2
        )
 
        plt.title("Future Passenger Forecast")
 
        plt.xlabel("Future Months")
 
        plt.ylabel("Passengers")
 
        plt.grid(True)
 
        plt.savefig("outputs/forecast.png")
 
        plt.show()
 
        print("Forecast Graph Saved Successfully.")

        return plt.gcf()
 
if __name__ == "__main__":

    # Create Visualizer
    visualizer = Visualizer()

    # ----------------------------
    # Actual vs Predicted
    # ----------------------------
    predictor = Predictor()

    actual, predicted = predictor.predict()

    visualizer.plot_predictions(actual, predicted)

    # ----------------------------
    # Future Forecast
    # ----------------------------
    forecaster = Forecaster()

    future = forecaster.forecast(future_months=12)

    visualizer.plot_future_forecast(future)

    print("\nVisualization Completed Successfully.")
 


