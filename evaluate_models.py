from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import pandas as pd
import joblib
import os

def evaluate_models(models, X_test, y_test, report_dir='../models/'):
    """
    Evaluate multiple machine learning models and save the evaluation reports.

    Parameters:
    - models: dict, dictionary of trained models
    - X_test: DataFrame, test features
    - y_test: Series, test labels
    - report_dir: str, directory to save evaluation reports

    Returns:
    - dict: evaluation metrics for all models
    """
    if not os.path.exists(report_dir):
        os.makedirs(report_dir)
    
    evaluation_results = {}
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        report = {
            'Classification Report': classification_report(y_test, y_pred, output_dict=True),
            'ROC AUC Score': roc_auc_score(y_test, y_proba),
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
        
        evaluation_results[name] = report
        
        # Save the evaluation report as a CSV file
        report_df = pd.DataFrame(report['Classification Report']).transpose()
        report_df_path = os.path.join(report_dir, f'{name}_classification_report.csv')
        report_df.to_csv(report_df_path, index=True)
        
        print(f"Evaluation report for '{name}' saved to {report_df_path}")
    
    return evaluation_results

def load_models(model_dir='../models/'):
    """
    Load all models from the specified directory.

    Parameters:
    - model_dir: str, directory containing the saved models

    Returns:
    - dict: dictionary of loaded models
    """
    models = {}
    for model_name in os.listdir(model_dir):
        if model_name.endswith('.pkl'):
            model_path = os.path.join(model_dir, model_name)
            model_key = model_name.replace('_model.pkl', '')
            models[model_key] = joblib.load(model_path)
            print(f"Model '{model_key}' loaded from {model_path}")
    
    return models