# Model Registry and Version Management
# src/register_model.py
from mlflow.tracking import MlflowClient

def manage_model_lifecycle():
    """Complete model lifecycle management"""
    
    client = MlflowClient()
    
    # 1. Get best model from experiments
    runs = mlflow.search_runs(
        experiment_ids=["1"],
        filter_string="metrics.roc_auc > 0.85",
        order_by=["metrics.roc_auc DESC"]
    )
    
    best_run = runs.iloc[0]
    
    # 2. Register model
    model_name = "equipment-failure-predictor"
    model_uri = f"runs:/{best_run.run_id}/model"
    
    model_version = client.create_model_version(
        name=model_name,
        source=model_uri,
        run_id=best_run.run_id
    )
    
    # 3. Add model description and tags
    client.update_model_version(
        name=model_name,
        version=model_version.version,
        description=f"XGBoost model with AUC: {best_run['metrics.roc_auc']:.3f}"
    )
    
    client.set_model_version_tag(
        name=model_name,
        version=model_version.version,
        key="data_version",
        value="v2.3"
    )
    
    # 4. Transition through stages
    # Staging for testing
    client.transition_model_version_stage(
        name=model_name,
        version=model_version.version,
        stage="Staging"
    )
    
    # After testing passes, move to Production
    client.transition_model_version_stage(
        name=model_name,
        version=model_version.version,
        stage="Production",
        archive_existing_versions=True  # Archive old production models
    )
    
    # 5. Load model for serving
    model = mlflow.pyfunc.load_model(
        f"models:/{model_name}/Production"
    )
    
    return model