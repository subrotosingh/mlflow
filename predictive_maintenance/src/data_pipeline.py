# src/data_pipeline.py
import mlflow
import pandas as pd
from datetime import datetime

def ingest_and_validate_data():
    """Ingest sensor data with version tracking"""
    with mlflow.start_run(run_name="data_ingestion"):
        
        # Load raw data
        raw_data = pd.read_parquet("data/raw/sensor_data.parquet")
        
        # Log data characteristics
        mlflow.log_param("data_source", "factory_sensors")
        mlflow.log_param("data_version", "v2.3")
        mlflow.log_param("row_count", len(raw_data))
        mlflow.log_param("column_count", len(raw_data.columns))
        mlflow.log_param("ingestion_time", datetime.now().isoformat())
        
        # Data validation
        missing_percentage = raw_data.isnull().mean().mean()
        mlflow.log_metric("missing_percentage", missing_percentage)
        
        # Save and log processed data
        processed_data = clean_data(raw_data)
        processed_path = "data/processed/cleaned_data.parquet"
        processed_data.to_parquet(processed_path)
        
        # Log as artifact
        mlflow.log_artifact(processed_path, "processed_data")
        
        # Log data profile
        profile = generate_data_profile(processed_data)
        mlflow.log_dict(profile, "data_profile.json")
        
        return processed_path