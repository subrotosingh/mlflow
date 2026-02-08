"""
FastAPI Dashboard for MLflow Monitoring
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd
from datetime import datetime, timedelta

app = FastAPI(title="MLflow Monitoring API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = MlflowClient()

class DashboardResponse(BaseModel):
    status: str
    data: Dict
    timestamp: datetime

@app.get("/", response_class=HTMLResponse)
async def dashboard_ui():
    """Serve dashboard UI"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>MLflow Monitoring Dashboard</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            .kpi { display: inline-block; margin: 10px; padding: 20px; background: #f0f0f0; }
            .chart { width: 100%; height: 400px; }
        </style>
    </head>
    <body>
        <h1>MLflow Monitoring Dashboard</h1>
        <div id="kpis"></div>
        <div id="charts"></div>
        <script>
            async function loadDashboard() {
                const response = await fetch('/api/summary');
                const data = await response.json();
                
                // Update KPIs
                document.getElementById('kpis').innerHTML = `
                    <div class="kpi">Total Runs: ${data.data.total_runs}</div>
                    <div class="kpi">Active Models: ${data.data.active_models}</div>
                    <div class="kpi">Avg Accuracy: ${(data.data.avg_accuracy * 100).toFixed(2)}%</div>
                `;
                
                // Create charts
                Plotly.newPlot('charts', data.data.charts, {title: 'Model Performance'});
            }
            loadDashboard();
            setInterval(loadDashboard, 300000); // Refresh every 5 minutes
        </script>
    </body>
    </html>
    """
    return html_content

@app.get("/api/summary", response_model=DashboardResponse)
async def get_dashboard_summary():
    """Get dashboard summary data"""
    try:
        # Get experiments
        experiments = client.search_experiments()
        
        # Get recent runs
        runs = mlflow.search_runs(
            experiment_ids=[exp.experiment_id for exp in experiments],
            max_results=1000
        )
        
        # Calculate summary
        summary = {
            "total_experiments": len(experiments),
            "total_runs": len(runs) if not runs.empty else 0,
            "active_models": len([m for m in client.search_registered_models()]),
            "avg_accuracy": runs["metrics.accuracy"].mean() if not runs.empty else 0,
            "charts": create_performance_charts(runs)
        }
        
        return DashboardResponse(
            status="success",
            data=summary,
            timestamp=datetime.now()
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/experiments/{experiment_name}/runs")
async def get_experiment_runs(experiment_name: str, days_back: int = 30):
    """Get runs for specific experiment"""
    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days_back)
    
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"attributes.start_time >= '{start_time.isoformat()}'"
    )
    
    return runs.to_dict(orient="records")

@app.get("/api/models")
async def get_model_registry():
    """Get model registry status"""
    models = client.search_registered_models()
    
    model_list = []
    for model in models:
        for version in model.latest_versions:
            model_list.append({
                "name": model.name,
                "version": version.version,
                "stage": version.current_stage,
                "created": version.creation_timestamp,
                "run_id": version.run_id
            })
    
    return model_list

def create_performance_charts(runs: pd.DataFrame) -> List[Dict]:
    """Create chart data for dashboard"""
    if runs.empty:
        return []
    
    charts = [
        {
            "type": "scatter",
            "x": runs["start_time"].tolist(),
            "y": runs["metrics.accuracy"].tolist(),
            "mode": "lines+markers",
            "name": "Accuracy"
        }
    ]
    
    return charts