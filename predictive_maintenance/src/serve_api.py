# Model Serving API
# src/serve_api.py
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd

app = FastAPI()

# Load production model
model = mlflow.pyfunc.load_model(
    "models:/equipment-failure-predictor/Production"
)

class PredictionRequest(BaseModel):
    sensor_data: dict
    machine_id: str
    timestamp: str

@app.post("/predict")
async def predict_failure(request: PredictionRequest):
    """API endpoint for predictions"""
    
    try:
        # Convert to DataFrame
        input_data = pd.DataFrame([request.sensor_data])
        
        # Make prediction
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[:, 1]
        
        # Log prediction to Mlflow for monitoring
        with mlflow.start_run(run_name="api_prediction"):
            mlflow.log_param("machine_id", request.machine_id)
            mlflow.log_param("timestamp", request.timestamp)
            mlflow.log_metric("failure_probability", float(probability[0]))
            mlflow.log_param("prediction", int(prediction[0]))
        
        return {
            "machine_id": request.machine_id,
            "failure_predicted": bool(prediction[0]),
            "failure_probability": float(probability[0]),
            "maintenance_recommended": probability[0] > 0.7,
            "model_version": model.metadata.run_id
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/model_info")
async def get_model_info():
    """Get current model information"""
    client = MlflowClient()
    
    model_versions = client.search_model_versions(
        f"name='equipment-failure-predictor'"
    )
    
    return {
        "production_version": next(
            (v for v in model_versions if v.current_stage == "Production"),
            None
        ),
        "staging_version": next(
            (v for v in model_versions if v.current_stage == "Staging"),
            None
        )
    }