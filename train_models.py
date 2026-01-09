from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import joblib
import os

def train_multiple_models(X_train, y_train, model_dir='../models/'):
    """
    Train multiple machine learning models and save them to disk.

    Parameters:
    - X_train: DataFrame, training features
    - y_train: Series, training target variable
    - model_dir: str, directory to save the trained models

    Returns:
    - dict: dictionary of trained models
    """
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'SVC': SVC(probability=True, random_state=42)
    }
    
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        model_path = os.path.join(model_dir, f'{name}_model.pkl')
        joblib.dump(model, model_path)
        print(f"Model '{name}' trained and saved to {model_path}")
    
    return trained_models