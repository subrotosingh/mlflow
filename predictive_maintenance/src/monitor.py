# Monitoring and Retraining Pipeline
# src/monitor.py
import mlflow
from datetime import datetime, timedelta

def monitor_model_performance():
    """Monitor model drift and trigger retraining"""
    
    # Load current production model
    model = mlflow.pyfunc.load_model(
        "models:/equipment-failure-predictor/Production"
    )
    
    # Get recent predictions from Mlflow
    client = MlflowClient()
    
    # Search for recent predictions
    recent_runs = mlflow.search_runs(
        experiment_ids=["api_predictions"],
        filter_string="attributes.start_time > '2024-01-01'",
        max_results=1000
    )
    
    # Calculate actual performance (when labels arrive)
    performance_metrics = calculate_performance(recent_runs)
    
    # Log monitoring metrics
    with mlflow.start_run(run_name="model_monitoring"):
        for metric, value in performance_metrics.items():
            mlflow.log_metric(metric, value)
        
        # Check for model drift
        drift_detected = check_for_drift(performance_metrics)
        mlflow.log_param("drift_detected", drift_detected)
        
        # Trigger retraining if drift detected
        if drift_detected:
            trigger_retraining_pipeline()
            mlflow.log_param("retraining_triggered", True)
            mlflow.log_param("retraining_time", datetime.now().isoformat())
    
    return performance_metrics

def trigger_retraining_pipeline():
    """Automated retraining pipeline"""
    
    # Run entire pipeline as Mlflow Project
    mlflow.projects.run(
        uri=".",
        entry_point="main",
        parameters={
            "retrain": "true",
            "data_version": "latest",
            "test_size": 0.2
        },
        experiment_name="automated_retraining",
        synchronous=False  # Run async
    )