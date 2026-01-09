import joblib
import pandas as pd

def load_model(model_name, model_dir='../models/'):
    model_path = f'{model_dir}{model_name}_model.pkl'
    try:
        model = joblib.load(model_path)
        print(f"Model '{model_name}' loaded from {model_path}.")
        return model
    except FileNotFoundError:
        print(f"Model file not found: {model_path}")
        return None

def predict_transaction(model, transaction, feature_columns):
    transaction_df = pd.DataFrame([transaction], columns=feature_columns)
    
    prediction = model.predict(transaction_df)
    probability = model.predict_proba(transaction_df)[:, 1]
    
    return bool(prediction[0]), probability[0]