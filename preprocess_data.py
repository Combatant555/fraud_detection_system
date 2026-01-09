from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import pandas as pd

def preprocess_data(df, target_column='Class', test_size=0.2, random_state=42):
    """
    Preprocess the data: handle imbalances, scale features, and split into train/test sets.

    Parameters:
    - df: DataFrame, the raw dataset
    - target_column: str, the name of the target column (default is 'Class')
    - test_size: float, the proportion of the dataset to include in the test split (default is 0.2)
    - random_state: int, random state for reproducibility (default is 42)

    Returns:
    - X_train_resampled: DataFrame, resampled and scaled training features
    - X_test_scaled: DataFrame, scaled testing features
    - y_train_resampled: Series, resampled training target variable
    - y_test: Series, testing target variable
    """
    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    # Handle imbalanced classes using SMOTE (Synthetic Minority Over-sampling Technique)
    smote = SMOTE(random_state=random_state)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    print(f"Data resampled using SMOTE. New training set shape: {X_train_resampled.shape}")

    # Feature scaling
    scaler = StandardScaler()
    X_train_resampled = scaler.fit_transform(X_train_resampled)
    X_test_scaled = scaler.transform(X_test)
    print("Features scaled using StandardScaler.")

    return X_train_resampled, X_test_scaled, y_train_resampled, y_test

def save_preprocessed_data(X_train, X_test, y_train, y_test, processed_path='../data/processed/'):
    """
    Saves preprocessed train and test datasets to CSV files.

    Parameters:
    - X_train: DataFrame, training features
    - X_test: DataFrame, testing features
    - y_train: Series, training target
    - y_test: Series, testing target
    - processed_path: str, directory path to save the processed data
    """
    try:
        # Save features and labels
        pd.DataFrame(X_train).to_csv(f'{processed_path}X_train.csv', index=False)
        pd.DataFrame(X_test).to_csv(f'{processed_path}X_test.csv', index=False)
        pd.DataFrame(y_train).to_csv(f'{processed_path}y_train.csv', index=False)
        pd.DataFrame(y_test).to_csv(f'{processed_path}y_test.csv', index=False)
        print(f"Preprocessed data saved successfully in {processed_path}.")
    except Exception as e:
        print(f"An error occurred while saving the preprocessed data: {str(e)}")