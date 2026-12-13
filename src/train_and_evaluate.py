"""Train/load all CineMatch models and create offline test-set metrics.

Run from the project root:
    python -m src.train_and_evaluate
"""
from pathlib import Path
import pandas as pd
from src.runtime_models import load_data, load_cf_models, train_or_load_svd, evaluate_all

def main():
    matrix,user_ids,item_ids,movies,train,val,test=load_data()
    print(f"Dataset: {len(user_ids)} users, {len(item_ids)} movies")
    print("Loading tuned User-Based and Item-Based models...")
    user_model,item_model=load_cf_models(matrix)
    print("Training/loading native TruncatedSVD...")
    svd_model=train_or_load_svd(matrix,force=True)
    print(f"SVD factors: {svd_model['n_components']}")
    print("Evaluating test split (RMSE, Precision@10, Recall@10)...")
    scores=evaluate_all(matrix,test,user_model,item_model,svd_model,k=10)
    out=Path("results/model_comparison.csv")
    out.parent.mkdir(exist_ok=True)
    scores.to_csv(out,index=False)
    print("\nFINAL TEST METRICS")
    print(scores.round(4).to_string(index=False))
    print(f"\nSaved: {out}")

if __name__=="__main__":
    main()
