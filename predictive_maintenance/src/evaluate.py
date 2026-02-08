# Model Evaluation and Comparison
# src/evaluate.py
import mlflow
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import json

def evaluate_model(model, X_test, y_test, model_name):
    """Comprehensive model evaluation"""
    
    with mlflow.start_run(run_name=f"eval_{model_name}"):
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'log_loss': log_loss(y_test, y_pred_proba)
        }
        
        # Log metrics
        for metric_name, value in metrics.items():
            mlflow.log_metric(metric_name, value)
        
        # Business metrics
        cost_savings = calculate_cost_savings(y_test, y_pred)
        mlflow.log_metric("estimated_cost_savings", cost_savings)
        
        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        mlflow.log_dict(report, "classification_report.json")
        
        # Confusion matrix plot
        fig = plot_confusion_matrix(y_test, y_pred)
        mlflow.log_figure(fig, "confusion_matrix.png")
        
        # Feature importance
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            })
            mlflow.log_table(importance_df, "feature_importance.json")
        
        return metrics