MLflow is an open-source platform, purpose-built to assist machine learning practitioners and teams in handling the complexities of the machine learning process. MLflow focuses on the full lifecycle for machine learning projects, ensuring that each phase is manageable, traceable, and reproducible.

Running the Mlflow Dashboard Locally

# Install Python 3.9+ (if not installed)
brew install python@3.9  # Mac
# OR
sudo apt-get install python3.9 python3-pip  # Ubuntu

# Check Python version
python3 --version  # Should be 3.9 or higher

# Install pip (if not installed)
python3 -m ensurepip --upgrade

# Navigate to your project directory
cd predictive_maintenance

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On Mac/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Your terminal should show (venv) prefix

# 1. Install minimal requirements
pip install mlflow pandas streamlit plotly

# 2. Start Mlflow tracking server (in separate terminal)
mlflow server \
    --backend-store-uri sqlite:///mlruns.db \
    --default-artifact-root ./mlruns \
    --host 0.0.0.0 \
    --port 5000

# 3. In another terminal, activate venv and run your training
cd predictive_maintenance
source venv/bin/activate

# Run a simple training to generate some data
python -c "
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri('http://localhost:5000')
mlflow.set_experiment('demo-experiment')

X, y = make_classification(n_samples=1000, n_features=20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    mlflow.log_param('n_estimators', 100)
    mlflow.log_metric('accuracy', accuracy)
    mlflow.sklearn.log_model(model, 'model')
    print(f'Logged run with accuracy: {accuracy:.2%}')
"

# 4. Launch the dashboard (in third terminal)
cd predictive_maintenance
source venv/bin/activate
streamlit run src/dashboard/monitoring_dashboard.py