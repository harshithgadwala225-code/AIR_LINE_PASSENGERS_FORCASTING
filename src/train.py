#---------
# Runs the complete training pipeline:
# loads data, preprocesses it, creates sequences,
# trains the RNN model, and saves the trained model.
#---------


"""
====================================================
Module : train.py
Project: Airline Passenger Forecasting
Purpose: Train the LSTM Model
====================================================
"""
 
from src.data_loader import DataLoader
from src.preprocessing import Preprocessor
from src.sequence_generator import SequenceGenerator
from src.train_test_split import TimeSeriesSplit
from src.model import ModelBuilder
from tensorflow.keras.callbacks import EarlyStopping
from src.visualization import Visualizer
 
 
class ModelTrainer:
 
    def __init__(self):
 
        self.data_path = "data/airline_passengers.csv"
 
    def train(self):
 
        # ----------------------------
        # Step 1 : Load Dataset
        # ----------------------------
 
        loader = DataLoader(self.data_path)
 
        df = loader.load_data()
 
        # ----------------------------
        # Step 2 : Preprocess
        # ----------------------------
 
        preprocessor = Preprocessor()
 
        scaled_df = preprocessor.scale_data(df)
 
        # ----------------------------
        # Step 3 : Generate Sequences
        # ----------------------------
 
        generator = SequenceGenerator(sequence_length=12)
 
        X, y = generator.create_sequences(scaled_df)
 
        # ----------------------------
        # Step 4 : Train Test Split
        # ----------------------------
 
        splitter = TimeSeriesSplit(train_size=0.80)
 
        X_train, X_test, y_train, y_test = splitter.split(X, y)
 
        # ----------------------------
        # Step 5 : Build Model
        # ----------------------------
 
        builder = ModelBuilder(
            model_type="lstm",
            input_shape=(12,1)
        )
 
        model = builder.build_model()
 
        # ----------------------------
        # Step 6 : Train Model
        # ----------------------------
 
        print("\nTraining Started...\n")
 
        early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

        history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=16,
        callbacks=[early_stop]
    )
 
        print("\nTraining Completed Successfully.")
 
        # ----------------------------
        # Step 7 : Save Model
        # ----------------------------
 
        model.save("models/lstm_model.keras")

        print("Model Saved Successfully.")

        # Plot the real training history
        visualizer = Visualizer()
        visualizer.plot_training_loss(history)

        return model, history
   
if __name__ == "__main__":
 
    trainer = ModelTrainer()
 
    model, history = trainer.train()