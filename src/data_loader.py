# ==========================================================
# data_loader.py
# Loads the dataset from the CSV file into the program.
# ==========================================================

# Import Libraries
import os
import pandas as pd


class DataLoader:
    """
    A class responsible for loading the time series dataset.
    """

    def __init__(self, file_path):
        """
        Constructor

        Parameters
        ----------
        file_path : str
            Path of the CSV dataset.
        """
        self.file_path = file_path

    def load_data(self):
        """
    Loads and preprocesses the airline passenger dataset.

    Returns
    -------
    pandas.DataFrame
        Cleaned time-series dataframe.
    """

    # -------------------------
    # Check if file exists
    # -------------------------
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(
                f"Dataset not found:\n{self.file_path}"
            )

        # -------------------------
        # Load CSV
        # -------------------------
        df = pd.read_csv(self.file_path)

        # -------------------------
        # Standardize column names
        # -------------------------
        df.columns = df.columns.str.strip().str.lower()

        # -------------------------
        # Convert month to datetime
        # -------------------------
        df["month"] = pd.to_datetime(df["month"])

        # -------------------------
        # Sort by date
        # -------------------------
        df = df.sort_values("month")

        # -------------------------
        # Set month as index
        # -------------------------
        df.set_index("month", inplace=True)

        # -------------------------
        # Set monthly frequency
        # -------------------------
        df = df.asfreq("MS")

        # -------------------------
        # Basic Information
        # -------------------------
        print("\nDataset Loaded Successfully")

        print("\nFirst 5 Rows")
        print(df.head())

        print("\nDataset Shape")
        print(df.shape)

        print("\nData Types")
        print(df.dtypes)

        print("\nMissing Values")
        print(df.isnull().sum())

        return df


# ==========================================================
# Test the Module
# ==========================================================

if __name__ == "__main__":

    DATA_PATH = "Data/airline_passengers.csv"

    loader = DataLoader(DATA_PATH)

    df = loader.load_data()

    print("\nProcessed Dataset")
    print(df.head())