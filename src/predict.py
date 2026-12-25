import argparse
import joblib
import pandas as pd
from pathlib import Path
from src.config import DEFAULT_THRESHOLD, DROP_COLS, MODEL_PATH

def predict_dataframe(
    df: pd.DataFrame,
    model_path: Path = MODEL_PATH,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    pipeline = joblib.load(model_path)
    
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip()
    if "Total Charges" in cleaned.columns:
        cleaned["Total Charges"] = pd.to_numeric(cleaned["Total Charges"], errors="coerce")
        
    existing_drops = [c for c in DROP_COLS if c in cleaned.columns]
    features = cleaned.drop(columns=existing_drops)
    
    probs = pipeline.predict_proba(features)[:, 1]
    preds = (probs >= threshold).astype(int)
    
    output = pd.DataFrame(index = df.index)
    if "CustomerID" in cleaned.columns:
        output["CustomerID"] = cleaned["CustomerID"]
    output["Churn_Probability"] = probs.round(4)
    output["Churn_Prediction"] = preds
    output["Churn_Prediction"] = output["Churn_Prediction"].map({0:"No", 1:"Yes"})
    return output

def main() -> None:
    parser = argparse.ArgumentParser(description="Score customers for churn risk.")
    parser.add_argument("--input", required=True, help="Path to input customer CSV.")
    parser.add_argument("--output", help="Optional path to save predictions CSV.")
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD, help=f"Probability cutoff (default: {DEFAULT_THRESHOLD})",  
    )    
    
    args = parser.parse_args()
    
    input_df = pd.read_csv(args.input)
    preds_df = predict_dataframe(input_df, threshold=args.threshold)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        preds_df.to_csv(out_path, index=False)
        print(f"Saved predictions to: {out_path}")
    else:
        print(preds_df.head(10).to_string(index=False))
        
if __name__ == "__main__":
    main()