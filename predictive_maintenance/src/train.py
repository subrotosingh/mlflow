# Model Training with Hyperparameter Tuning
# src/train.py
import mlflow
import mlflow.xgboost
import mlflow.sklearn
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import optuna

def train_with_hyperparameter_tuning(X_train, y_train, model_type="xgboost"):
    """Train model with hyperparameter optimization"""
    
    mlflow.set_experiment("model-training")
    
    # Define hyperparameter search space
    if model_type == "xgboost":
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.8, 0.9, 1.0]
        }
    elif model_type == "randomforest":
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10]
        }
    
    # Grid search with Mlflow autologging
    mlflow.sklearn.autolog()
    
    best_models = []
    
    for params in param_grid:
        with mlflow.start_run(nested=True):
            mlflow.log_params(params)
            
            if model_type == "xgboost":
                model = XGBClassifier(**params, random_state=42)
            else:
                model = RandomForestClassifier(**params, random_state=42)
            
            # Train
            model.fit(X_train, y_train)
            
            # Evaluate
            train_score = model.score(X_train, y_train)
            mlflow.log_metric("train_accuracy", train_score)
            
            # Log model
            if model_type == "xgboost":
                mlflow.xgboost.log_model(model, "model")
            else:
                mlflow.sklearn.log_model(model, "model")
            
            best_models.append({
                'model': model,
                'params': params,
                'score': train_score,
                'run_id': mlflow.active_run().info.run_id
            })
    
    # Select best model
    best_model = max(best_models, key=lambda x: x['score'])
    
    # Log best model info to parent run
    with mlflow.start_run(run_name=f"best_{model_type}"):
        mlflow.log_params(best_model['params'])
        mlflow.log_metric("best_score", best_model['score'])
        mlflow.log_param("best_run_id", best_model['run_id'])
        
        # Register the best model
        model_uri = f"runs:/{best_model['run_id']}/model"
        mlflow.register_model(model_uri, "equipment-failure-predictor")
    
    return best_model['model']