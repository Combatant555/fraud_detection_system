import pandas as pd

def load_data(file_path):
    """
    Loads the credit card dataset from a CSV file.

    Parameters:
    - file_path: str, path to the CSV file

    Returns:
    - DataFrame: pandas DataFrame containing the dataset
    """
    try:
        data = pd.read_csv(file_path)
        print(f"Data successfully loaded from {file_path}.")
        return data
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None
    except pd.errors.EmptyDataError:
        print(f"No data: {file_path} is empty.")
        return None
    except Exception as e:
        print(f"An error occurred while loading the data: {str(e)}")
        return None

def save_data(df, file_path):
    """
    Saves a DataFrame to a CSV file.

    Parameters:
    - df: DataFrame, the data to save
    - file_path: str, the file path where the data should be saved
    """
    try:
        df.to_csv(file_path, index=False)
        print(f"Data successfully saved to {file_path}.")
    except Exception as e:
        print(f"An error occurred while saving the data: {str(e)}")