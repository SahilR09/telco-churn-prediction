import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import(
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier 

from src.config import(
    DATA_PATH,
    DEFAULT_THRESHOLD,
    DROP_COLS,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)

def load_and_clean_data(csv_path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    return df

def build_pipeline(numeric_cols : list[str], categorical_cols: list[str], scale_pos_weight: float) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy = "median")),
            ("scaler", StandardScaler()),
        ]
    )
    
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    
    model = XGBClassifier(
        n_estimators = 200,
        learning_rate = 0.05,
        max_depth = 4,
        scale_pos_weight = scale_pos_weight,
        eval_metric = "logloss",
        random_state = RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

def main() -> None:
    df = load_and_clean_data()
    
    target_series = df[TARGET_COL].astype(str).str.strip().str.lower()
    y = target_series.map({"no": 0, "yes": 1})

    if y.isna().any():
        bad_values = (
            df.loc[y.isna(), TARGET_COL].value_counts(dropna=False).to_dict()
        )
        raise ValueError(f"Unmapped {TARGET_COL} values found: {bad_values}")
    existing_drops = [c for c in DROP_COLS if c in df.columns]
    X = df.drop(columns=existing_drops)
    
    numeric_cols = X.select_dtypes(include = [np.number]).columns.tolist()
    categrical_cols = X.select_dtypes(exclude = [np.number]).columns.tolist()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size = TEST_SIZE, stratify = y, random_state = RANDOM_STATE,
    )
    
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    
    pipeline = build_pipeline(numeric_cols, categrical_cols, scale_pos_weight)
    pipeline.fit(X_train, y_train)
    
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred_default = (y_prob >= 0.50).astype(int)
    y_pred_tuned = (y_prob >= DEFAULT_THRESHOLD).astype(int)
    
    print(f"scale_pos_weight (train): {scale_pos_weight: .4f}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, y_prob): .4f}")
    print(
            f"Default @ 0.50 -> Acc: {accuracy_score(y_test, y_pred_default):.4f}, "
            f"Prec: {precision_score(y_test, y_pred_default):.4f}, "
            f"Rec: {recall_score(y_test, y_pred_default):.4f}, "
            f"F1: {f1_score(y_test, y_pred_default):.4f}"
    )
    print(
        f"Tuned @ {DEFAULT_THRESHOLD:.2f} -> Acc: {accuracy_score(y_test, y_pred_tuned):.4f}, "
        f"Prec: {precision_score(y_test, y_pred_tuned):.4f}, "
        f"Rec: {recall_score(y_test, y_pred_tuned):.4f}, "
        f"F1: {f1_score(y_test, y_pred_tuned):.4f}\n"
    )
    print(classification_report(y_test, y_pred_tuned, digits=4))
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved pipeline to: {MODEL_PATH}")
    
if __name__ == "__main__":
    main()
