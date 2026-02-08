# src/feature_engineering.py
import mlflow
import mlflow.sklearn
from sklearn.preprocessing import StandardScaler
import joblib

def create_features(data_path, feature_set="default"):
    """Create features with different strategies"""
    
    mlflow.set_experiment("feature-engineering")
    
    with mlflow.start_run(run_name=f"features_{feature_set}"):
        
        # Load data
        data = pd.read_parquet(data_path)
        
        # Different feature strategies
        if feature_set == "basic":
            features = create_basic_features(data)
        elif feature_set == "advanced":
            features = create_advanced_features(data)
        elif feature_set == "window":
            features = create_window_features(data)
        
        # Log feature info
        mlflow.log_param("feature_set", feature_set)
        mlflow.log_param("feature_count", features.shape[1])
        mlflow.log_metric("feature_correlation", 
                         calculate_feature_correlation(features))
        
        # Scale features
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(features)
        
        # Save and log scaler
        scaler_path = f"models/scaler_{feature_set}.pkl"
        joblib.dump(scaler, scaler_path)
        mlflow.log_artifact(scaler_path)
        
        # Log feature importance plot
        plot_feature_importance(features)
        mlflow.log_artifact("feature_importance.png")
        
        return scaled_features, scaler_path