"""
Comprehensive Mlflow Monitoring Dashboard
"""

import mlflow
import mlflow.tracking
from mlflow.tracking import MlflowClient
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class MlflowMonitoringDashboard:
    def __init__(self, tracking_uri="http://localhost:5000"):
        """Initialize dashboard with Mlflow connection"""
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()
        self.experiments = self.client.search_experiments()
        
    def create_executive_dashboard(self):
        """Create executive summary dashboard"""
        st.set_page_config(layout="wide")
        st.title("MLOps Monitoring Dashboard")
        
        # Sidebar filters
        st.sidebar.header("Filters")
        selected_experiment = st.sidebar.selectbox(
            "Select Experiment",
            [exp.name for exp in self.experiments]
        )
        
        days_back = st.sidebar.slider("Days to look back", 1, 90, 30)
        
        # Get data
        experiment = self.client.get_experiment_by_name(selected_experiment)
        runs = self.get_recent_runs(experiment.experiment_id, days_back)
        
        # Dashboard layout
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            self.display_kpi_card(runs, "Total Runs", len(runs))
        
        with col2:
            avg_accuracy = runs["metrics.accuracy"].mean() if not runs.empty else 0
            self.display_kpi_card(runs, "Avg Accuracy", f"{avg_accuracy:.2%}")
        
        with col3:
            best_run = runs.loc[runs["metrics.accuracy"].idxmax()] if not runs.empty else None
            self.display_kpi_card(runs, "Best Accuracy", 
                                 f"{best_run['metrics.accuracy']:.2%}" if best_run is not None else "N/A")
        
        with col4:
            active_models = self.get_active_models_count()
            self.display_kpi_card(runs, "Active Models", active_models)
        
        # Charts section
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Model Performance Over Time")
            self.plot_metrics_trend(runs)
        
        with col2:
            st.subheader("Experiment Comparison")
            self.plot_experiment_comparison()
        
        # Detailed tables
        st.markdown("---")
        st.subheader("Recent Runs")
        self.display_runs_table(runs)
        
        st.subheader("Model Registry")
        self.display_model_registry()
        
        # Drift detection
        st.markdown("---")
        st.subheader("Model Drift Detection")
        self.display_drift_alerts()
    
    def get_recent_runs(self, experiment_id, days_back=30):
        """Get recent runs from Mlflow"""
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days_back)
        
        runs = mlflow.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"attributes.start_time >= '{start_time.isoformat()}'",
            order_by=["attributes.start_time DESC"]
        )
        
        return runs
    
    def get_active_models_count(self):
        """Count models in production"""
        models = self.client.search_registered_models()
        active_count = 0
        for model in models:
            for version in model.latest_versions:
                if version.current_stage == "Production":
                    active_count += 1
        return active_count
    
    def display_kpi_card(self, runs, title, value):
        """Display KPI card"""
        st.metric(label=title, value=value)
    
    def plot_metrics_trend(self, runs):
        """Plot metrics trend over time"""
        if runs.empty:
            st.warning("No runs found in selected period")
            return
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=("Accuracy Trend", "Loss Trend")
        )
        
        # Plot accuracy
        fig.add_trace(
            go.Scatter(
                x=runs["start_time"],
                y=runs["metrics.accuracy"],
                mode="lines+markers",
                name="Accuracy",
                line=dict(color="blue")
            ),
            row=1, col=1
        )
        
        # Plot loss if available
        if "metrics.loss" in runs.columns:
            fig.add_trace(
                go.Scatter(
                    x=runs["start_time"],
                    y=runs["metrics.loss"],
                    mode="lines+markers",
                    name="Loss",
                    line=dict(color="red")
                ),
                row=2, col=1
            )
        
        fig.update_layout(height=400, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    
    def plot_experiment_comparison(self):
        """Compare metrics across experiments"""
        experiment_metrics = []
        
        for exp in self.experiments[:5]:  # Limit to 5 experiments
            runs = self.get_recent_runs(exp.experiment_id, days_back=7)
            if not runs.empty:
                experiment_metrics.append({
                    "experiment": exp.name,
                    "avg_accuracy": runs["metrics.accuracy"].mean(),
                    "run_count": len(runs)
                })
        
        if experiment_metrics:
            df = pd.DataFrame(experiment_metrics)
            fig = go.Figure(data=[
                go.Bar(
                    x=df["experiment"],
                    y=df["avg_accuracy"],
                    text=df["avg_accuracy"].apply(lambda x: f"{x:.2%}"),
                    textposition="auto",
                )
            ])
            fig.update_layout(
                title="Average Accuracy by Experiment (Last 7 days)",
                yaxis_title="Accuracy",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No experiment data available")
    
    def display_runs_table(self, runs):
        """Display runs in a formatted table"""
        if runs.empty:
            st.info("No runs to display")
            return
        
        # Select and rename columns for display
        display_cols = [
            "run_id", "start_time", "status", 
            "metrics.accuracy", "metrics.precision", "metrics.recall",
            "params.model_type", "tags.mlflow.runName"
        ]
        
        available_cols = [col for col in display_cols if col in runs.columns]
        display_df = runs[available_cols].copy()
        
        # Format columns
        if "start_time" in display_df.columns:
            display_df["start_time"] = pd.to_datetime(display_df["start_time"]).dt.strftime("%Y-%m-%d %H:%M")
        
        # Rename columns for better display
        display_df.columns = [col.replace("metrics.", "").replace("params.", "").replace("tags.", "") 
                            for col in display_df.columns]
        
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )
    
    def display_model_registry(self):
        """Display model registry status"""
        models = self.client.search_registered_models()
        
        if not models:
            st.info("No models in registry")
            return
        
        registry_data = []
        for model in models:
            for version in model.latest_versions:
                registry_data.append({
                    "Model Name": model.name,
                    "Version": version.version,
                    "Stage": version.current_stage,
                    "Created": datetime.fromtimestamp(version.creation_timestamp/1000).strftime("%Y-%m-%d"),
                    "Run ID": version.run_id
                })
        
        registry_df = pd.DataFrame(registry_data)
        
        # Color code stages
        def color_stage(val):
            if val == "Production":
                return "background-color: #4CAF50; color: white;"
            elif val == "Staging":
                return "background-color: #FFC107; color: black;"
            elif val == "Archived":
                return "background-color: #9E9E9E; color: white;"
            return ""
        
        styled_df = registry_df.style.applymap(color_stage, subset=["Stage"])
        st.dataframe(styled_df, use_container_width=True, hide_index=True)
    
    def display_drift_alerts(self):
        """Display model drift alerts"""
        # Get production models
        models = self.client.search_registered_models()
        
        alerts = []
        for model in models:
            prod_versions = [v for v in model.latest_versions 
                           if v.current_stage == "Production"]
            
            for version in prod_versions:
                # Get model run
                run = self.client.get_run(version.run_id)
                
                # Get recent predictions
                recent_runs = self.get_recent_runs(
                    run.info.experiment_id,
                    days_back=7
                )
                
                if not recent_runs.empty:
                    # Calculate drift
                    baseline_acc = run.data.metrics.get("accuracy", 0)
                    current_acc = recent_runs["metrics.accuracy"].mean()
                    
                    drift = abs(current_acc - baseline_acc)
                    
                    if drift > 0.05:  # 5% drift threshold
                        alerts.append({
                            "model": model.name,
                            "version": version.version,
                            "baseline_accuracy": baseline_acc,
                            "current_accuracy": current_acc,
                            "drift": drift,
                            "status": "⚠️ High Drift"
                        })
        
        if alerts:
            alerts_df = pd.DataFrame(alerts)
            st.dataframe(alerts_df, use_container_width=True, hide_index=True)
        else:
            st.success("✅ No drift detected in production models")

# CLI Interface
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="MLflow Monitoring Dashboard")
    parser.add_argument("--tracking-uri", default="http://localhost:5000",
                       help="Mlflow tracking server URI")
    parser.add_argument("--port", type=int, default=8501,
                       help="Port for Streamlit dashboard")
    
    args = parser.parse_args()
    
    # Initialize dashboard
    dashboard = MlflowMonitoringDashboard(args.tracking_uri)
    
    # For Streamlit, you would typically run this as:
    # streamlit run src/dashboard/monitoring_dashboard.py
    # But for CLI interface, we can create reports
    dashboard.create_executive_dashboard()

if __name__ == "__main__":
    main()