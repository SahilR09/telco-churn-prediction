# Telco Customer Churn Prediction

End-to-end churn prediction pipeline built with `scikit-learn` (`ColumnTransformer` + `Pipeline`) and `XGBoost`, moving exploratory notebook experiments into modular `src/` scripts.

## Project Structure

```text
telco-churn-prediction/
├── data/
│   └── Telco_customer_churn.csv
├── models/
│   ├── xgb_churn_pipeline.joblib
│   └── sample_predictions.csv
├── notebooks/
│   └── 01_eda_and_experiments.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── train.py
│   └── predict.py
├── .gitignore
└── requirements.txt
```

## Data & Leakage Hygiene

- **Dataset:** 7,043 rows and 33 raw columns; column names are stripped and `Total Charges` is coerced to numeric (11 zero-tenure rows imputed via median inside the pipeline).
- **Split:** Stratified 80/20 train/test split (`random_state=42`).
- **Leakage prevention:** `DROP_COLS` in `src/config.py` excludes IDs, geography, target, and post-outcome/leakage fields (`Churn Label`, `Churn Value`, `Churn Score`, `Churn Reason`, `CLTV`, etc.), keeping 19 input features.

## Results (Leakage-Free XGBoost)

- `scale_pos_weight`: `2.7686` (computed on the training split only)
- **Test ROC-AUC:** `0.8541`

| Threshold | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| `0.50` (default) | `0.7559` | `0.5266` | `0.7941` | `0.6333` |
| `0.45` (tuned) | `0.7480` | `0.5157` | `0.8369` | `0.6381` |

## Setup & Usage

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.train
python -m src.predict --input data/Telco_customer_churn.csv --output models/sample_predictions.csv
```
