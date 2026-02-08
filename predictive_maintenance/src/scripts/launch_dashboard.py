#!/usr/bin/env python3
"""
Launch Mlflow Monitoring Dashboard
"""

import subprocess
import sys
import argparse
from pathlib import Path

def launch_streamlit_dashboard():
    """Launch Streamlit dashboard"""
    dashboard_path = Path(__file__).parent.parent / "src" / "dashboard" / "monitoring_dashboard.py"
    
    cmd = [
        "streamlit", "run",
        str(dashboard_path),
        "--server.port", "8501",
        "--server.address", "0.0.0.0",
        "--theme.base", "dark"
    ]
    
    print(f"Launching dashboard on http://localhost:8501")
    subprocess.run(cmd)

def launch_fastapi_dashboard():
    """Launch FastAPI dashboard"""
    api_path = Path(__file__).parent.parent / "src" / "dashboard" / "api_dashboard.py"
    
    cmd = [
        "uvicorn", "src.dashboard.api_dashboard:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--reload"
    ]
    
    print(f"Launching API dashboard on http://localhost:8000")
    subprocess.run(cmd)

def main():
    parser = argparse.ArgumentParser(description="Launch ML Monitoring Dashboard")
    parser.add_argument("--type", choices=["streamlit", "fastapi", "both"],
                       default="streamlit",
                       help="Dashboard type to launch")
    
    args = parser.parse_args()
    
    if args.type == "streamlit":
        launch_streamlit_dashboard()
    elif args.type == "fastapi":
        launch_fastapi_dashboard()
    elif args.type == "both":
        # Launch both in background
        import threading
        t1 = threading.Thread(target=launch_streamlit_dashboard)
        t2 = threading.Thread(target=launch_fastapi_dashboard)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

if __name__ == "__main__":
    main()