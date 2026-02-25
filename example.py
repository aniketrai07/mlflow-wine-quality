# Wine Quality Regression with MLflow Tracking
# Dataset: UCI Wine Quality (red wine) via MLflow test datasets repo

import os
import warnings
import sys
import logging
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet

import mlflow
import mlflow.sklearn


logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


def get_tracking_uri():
    """Return tracking URI.
    Priority:
    1) User-provided env var MLFLOW_TRACKING_URI
    2) Local file store in ./mlruns
    """
    return os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # Set tracking BEFORE starting the run (prevents remote timeouts if remote URI is unreachable)
    mlflow.set_tracking_uri(get_tracking_uri())

    # Optional: set an experiment name (creates one if missing)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "WineQuality_ElasticNet"))

    # Read the wine-quality csv file from the URL
    csv_url = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"
    try:
        data = pd.read_csv(csv_url, sep=";")
    except Exception as e:
        logger.exception("Unable to download dataset. Check internet. Error: %s", e)
        raise

    # Split the data into training and test sets. (0.75, 0.25) split.
    train, test = train_test_split(data, test_size=0.25, random_state=42)

    # The predicted column is "quality" which is a scalar from [3, 9]
    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train[["quality"]]
    test_y = test[["quality"]]

    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    with mlflow.start_run(run_name=f"ElasticNet_alpha={alpha}_l1={l1_ratio}"):
        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x, train_y)

        predicted_qualities = lr.predict(test_x)

        rmse, mae, r2 = eval_metrics(test_y, predicted_qualities)

        print(f"Elasticnet model (alpha={alpha:.6f}, l1_ratio={l1_ratio:.6f}):")
        print(f"  RMSE: {rmse}")
        print(f"  MAE:  {mae}")
        print(f"  R2:   {r2}")

        # Log params + metrics
        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("rmse", float(rmse))
        mlflow.log_metric("mae", float(mae))
        mlflow.log_metric("r2", float(r2))

        # Log model
        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        # Model registry needs a non-file backend (e.g., server with DB)
        if tracking_url_type_store != "file":
            mlflow.sklearn.log_model(lr, "model", registered_model_name="ElasticnetWineModel")
        else:
            mlflow.sklearn.log_model(lr, "model")
