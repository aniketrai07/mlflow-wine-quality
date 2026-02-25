# MLflow Basic Demo (Fixed: Local Tracking by Default)

This project trains regression models on the Wine Quality dataset and logs parameters, metrics, and models to **MLflow**.

## 1) Setup (Windows PowerShell)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 2) Run ElasticNet example

```powershell
python example.py
```

You can also pass alpha and l1_ratio:

```powershell
python example.py 0.7 0.3
```

## 3) Run multi-model comparison (includes 5 extra algorithms)

Models included:
- LinearRegression
- Ridge
- Lasso
- ElasticNet
- RandomForestRegressor
- GradientBoostingRegressor

```powershell
python multi_models.py
```

## 4) Open MLflow UI

```powershell
mlflow ui
```

Open: http://127.0.0.1:5000

## Optional: Remote tracking

If you have a working remote tracking server, set:

```powershell
$env:MLFLOW_TRACKING_URI="http://<your-server>:5000"
```

Or for DagsHub:

```powershell
$env:MLFLOW_TRACKING_URI="https://dagshub.com/<user>/<repo>.mlflow"
```

(If the remote server is down/unreachable, you'll see timeouts. Local tracking avoids that.)

## Notes
- MLflow runs are stored in `./mlruns/` when using local tracking.
- `mlruns/` is ignored by git using `.gitignore`.
