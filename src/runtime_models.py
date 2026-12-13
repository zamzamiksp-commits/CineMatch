"""Runtime model loading and offline evaluation helpers for CineMatch."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

def load_data():
    z = np.load(DATA / "train_matrix.npz")
    matrix, user_ids, item_ids = z["matrix"], z["user_ids"], z["item_ids"]
    movies = pd.read_csv(DATA / "movies.csv")
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    test = pd.read_csv(DATA / "test.csv")
    return matrix, user_ids, item_ids, movies, train, val, test

def load_cf_models(matrix):
    from src.user_based import UserBasedCF
    from src.item_based import ItemBasedCF
    user_info = json.loads((MODELS / "user_based.json").read_text())
    item_info = json.loads((MODELS / "item_based.json").read_text())
    user_sim = np.load(MODELS / "user_based.npz")["similarity"]
    item_sim = np.load(MODELS / "item_based.npz")["similarity"]
    user = UserBasedCF(k=user_info["k"], min_common=user_info["min_common"]).fit(matrix, user_sim)
    item = ItemBasedCF(k=item_info["k"], shrinkage=item_info["shrinkage"],
                       metric=item_info["metric"]).fit(matrix, item_sim)
    return user, item

def train_or_load_svd(matrix, force=False):
    """Native truncated-SVD factorization; does not require scikit-surprise."""
    path = MODELS / "svd_numpy.npz"
    info_path = MODELS / "svd_numpy.json"
    if path.exists() and info_path.exists() and not force:
        z = np.load(path)
        info = json.loads(info_path.read_text())
        return {"user_factors": z["user_factors"], "item_factors": z["item_factors"],
                "user_mean": z["user_mean"], "item_count": z["item_count"],
                "n_components": info["n_components"]}
    # Center observed ratings by each user's mean; missing entries remain zero.
    mask = np.isfinite(matrix)
    global_mean = float(np.nanmean(matrix))
    counts = mask.sum(axis=1)
    user_mean = np.divide(np.nansum(matrix, axis=1), counts,
                          out=np.full(matrix.shape[0], global_mean), where=counts > 0)
    centered = np.where(mask, matrix - user_mean[:, None], 0.0).astype(np.float32)
    n_components = min(50, min(centered.shape) - 1)
    svd = TruncatedSVD(n_components=n_components, n_iter=7, random_state=42)
    user_factors = svd.fit_transform(centered).astype(np.float32)
    item_factors = svd.components_.T.astype(np.float32)
    item_count = mask.sum(axis=0).astype(np.int32)
    MODELS.mkdir(exist_ok=True)
    np.savez_compressed(path, user_factors=user_factors, item_factors=item_factors,
                        user_mean=user_mean.astype(np.float32), item_count=item_count)
    info_path.write_text(json.dumps({"method":"sklearn TruncatedSVD",
                                     "n_components":int(n_components),
                                     "random_state":42}, indent=2))
    return {"user_factors":user_factors, "item_factors":item_factors,
            "user_mean":user_mean, "item_count":item_count,
            "n_components":n_components}

def svd_predict(model, u, items=None):
    if items is None:
        items = np.arange(model["item_factors"].shape[0])
    items = np.asarray(items, dtype=int)
    return np.clip(model["user_mean"][u] +
                   model["user_factors"][u] @ model["item_factors"][items].T, 1, 5)

def weighted_popularity(train, movies):
    agg = train.groupby("item_id").rating.agg(["count","mean"]).reset_index()
    C = float(train.rating.mean())
    m = 20
    agg["score"] = (agg["count"]/(agg["count"]+m))*agg["mean"] + (m/(agg["count"]+m))*C
    return agg.merge(movies[["item_id","title","genres"]], on="item_id", how="right").fillna(
        {"count":0,"mean":C,"score":C,"genres":""}
    ).sort_values(["score","count"], ascending=False)

def evaluate_all(matrix, test, user_model, item_model, svd_model, k=10):
    rows = []
    # Rating prediction metrics on the untouched test split.
    for name, model in [("User-Based CF", user_model), ("Item-Based CF", item_model)]:
        errors=[]
        for u, group in test.groupby("user_idx"):
            items=group.item_idx.to_numpy(dtype=int)
            if name == "User-Based CF":
                all_pred,_=model.predict_user(int(u))
                pred=all_pred[items]
            else:
                pred,_=model.predict_user(int(u), items=items)
            errors.extend((group.rating.to_numpy()-pred).tolist())
        rows.append({"Model":name,"RMSE":float(np.sqrt(np.mean(np.square(errors))))})
    errors=[]
    for u, group in test.groupby("user_idx"):
        pred=svd_predict(svd_model,int(u),group.item_idx.to_numpy(dtype=int))
        errors.extend((group.rating.to_numpy()-pred).tolist())
    rows.append({"Model":"Matrix Factorization (SVD)","RMSE":float(np.sqrt(np.mean(np.square(errors))))})

    # Top-K ranking: positives are held-out ratings >= 4; candidates are unseen items.
    for row in rows:
        row["Precision@10"]=np.nan
        row["Recall@10"]=np.nan
    metrics={name:{"p":[],"r":[]} for name in
             ["User-Based CF","Item-Based CF","Matrix Factorization (SVD)"]}
    grouped={int(u):g for u,g in test.groupby("user_idx")}
    for u, group in grouped.items():
        relevant=set(group.loc[group.rating>=4,"item_idx"].astype(int))
        if not relevant:
            continue
        seen=np.flatnonzero(np.isfinite(matrix[u]))
        candidates=np.ones(matrix.shape[1],dtype=bool)
        candidates[seen]=False
        # Use predictions for all items to rank the candidate set.
        pu,_=user_model.predict_user(u)
        pi,_=item_model.predict_user(u)
        ps=svd_predict(svd_model,u)
        for name, scores in [("User-Based CF",pu),("Item-Based CF",pi),
                             ("Matrix Factorization (SVD)",ps)]:
            idx=np.flatnonzero(candidates)
            top=idx[np.argsort(-scores[idx],kind="stable")[:k]]
            hits=len(set(map(int,top)) & relevant)
            metrics[name]["p"].append(hits/k)
            metrics[name]["r"].append(hits/len(relevant))
    for row in rows:
        m=metrics[row["Model"]]
        row["Precision@10"]=float(np.mean(m["p"])) if m["p"] else 0.0
        row["Recall@10"]=float(np.mean(m["r"])) if m["r"] else 0.0
    return pd.DataFrame(rows)

def prepare():
    matrix,user_ids,item_ids,movies,train,val,test=load_data()
    user_model,item_model=load_cf_models(matrix)
    svd_model=train_or_load_svd(matrix)
    return matrix,user_ids,item_ids,movies,train,val,test,user_model,item_model,svd_model
