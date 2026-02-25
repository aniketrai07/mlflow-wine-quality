import warnings
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature


warnings.filterwarnings("ignore")
np.random.seed(40)


def eval_metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return rmse, mae, r2


def get_tracking_uri():
    return os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns")


def main():
    # Local tracking by default
    mlflow.set_tracking_uri(get_tracking_uri())
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "WineQuality_Model_Comparison"))

    csv_url = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"
    data = pd.read_csv(csv_url, sep=";")

    train, test = train_test_split(data, test_size=0.25, random_state=42)

    X_train = train.drop(["quality"], axis=1)
    y_train = train["quality"]
    X_test = test.drop(["quality"], axis=1)
    y_test = test["quality"]

    models = {
        # baseline + regularized linear models
        "LinearRegression": LinearRegression(),
        "Ridge(alpha=1.0)": Ridge(alpha=1.0, random_state=42),
        "Lasso(alpha=0.01)": Lasso(alpha=0.01, random_state=42),
        "ElasticNet(a=0.5,l1=0.5)": ElasticNet(alpha=0.5, l1_ratio=0.5, random_state=42),

        # tree ensembles
        "RandomForest(n=200)": RandomForestRegressor(n_estimators=200, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }

    for run_name, model in models.items():
        with mlflow.start_run(run_name=run_name):
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            rmse, mae, r2 = eval_metrics(y_test, preds)

            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2", r2)

            # Log a small set of params
            if hasattr(model, "get_params"):
                params = model.get_params()
                for k, v in params.items():
                    if isinstance(v, (str, int, float, bool)) or v is None:
                        mlflow.log_param(k, v)

            signature = infer_signature(X_test, preds)
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                signature=signature,
                input_example=X_test.head(5),
            )

            print(f"{run_name} -> RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")


if __name__ == "__main__":
    main()
