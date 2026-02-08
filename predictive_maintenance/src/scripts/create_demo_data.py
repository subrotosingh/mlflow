import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np
from datetime import datetime, timedelta
import random

def create_demo_data():
    """Create demo experiments and runs"""
    
    # Set tracking URI
    mlflow.set_tracking_uri("http://localhost:5000")
    
    # Create some experiments
    experiments = [
        "predictive-maintenance",
        "customer-churn",
        "fraud-detection",
        "sales-forecast",
        "image-classification"
    ]
    
    for exp_name in experiments:
        try:
            mlflow.create_experiment(exp_name)
        except:
            pass  # Experiment already exists
    
    # Generate demo runs
    print("Generating demo MLflow data...")
    
    for i in range(50):  # Create 50 runs
        # Select random experiment
        exp_name = random.choice(experiments)
        mlflow.set_experiment(exp_name)
        
        # Create synthetic data
        X, y = make_classification(
            n_samples=1000,
            n_features=random.randint(10, 30),
            n_informative=random.randint(5, 15)
        )
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        
        # Random past date for timeline
        days_ago = random.randint(0, 60)
        run_date = datetime.now() - timedelta(days=days_ago)
        
        with mlflow.start_run(run_name=f"run_{i+1}"):
            # Random model type
            model_type = random.choice(['rf', 'xgb', 'lr'])
            
            if model_type == 'rf':
                model = RandomForestClassifier(
                    n_estimators=random.choice([50, 100, 200]),
                    max_depth=random.choice([5, 10, None]),
                    random_state=42
                )
                mlflow.log_param("model_type", "RandomForest")
                mlflow.log_param("n_estimators", model.n_estimators)
                mlflow.log_param("max_depth", model.max_depth)
                
            elif model_type == 'xgb':
                model = XGBClassifier(
                    n_estimators=random.choice([50, 100]),
                    max_depth=random.choice([3, 5, 7]),
                    learning_rate=random.uniform(0.01, 0.3),
                    random_state=42
                )
                mlflow.log_param("model_type", "XGBoost")
                mlflow.log_param("learning_rate", model.learning_rate)
                
            else:  # lr
                model = LogisticRegression(
                    C=random.uniform(0.1, 10),
                    solver='lbfgs',
                    random_state=42
                )
                mlflow.log_param("model_type", "LogisticRegression")
                mlflow.log_param("C", model.C)
            
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            # Log metrics
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_score", f1)
            
            if y_pred_proba is not None:
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                mlflow.log_metric("roc_auc", roc_auc)
            
            # Log some additional params
            mlflow.log_param("data_size", len(X_train))
            mlflow.log_param("n_features", X.shape[1])
            mlflow.log_param("run_date", run_date.date().isoformat())
            
            # Log model
            if model_type == 'rf':
                mlflow.sklearn.log_model(model, "model")
            elif model_type == 'xgb':
                mlflow.xgboost.log_model(model, "model")
            else:
                mlflow.sklearn.log_model(model, "model")
            
            print(f"Created run {i+1}/50 in experiment '{exp_name}' with accuracy: {accuracy:.2%}")
    
    print("\n✅ Demo data created successfully!")
    print("📊 Check MLflow UI: http://localhost:5000")

if __name__ == "__main__":
    create_demo_data()