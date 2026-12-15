"""Ubah MovieLens Latest Small ke format yang sama dengan src/preprocessing.py."""
import io
import json
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from src.preprocessing import (ROOT, OUT_DIR, check_quality, clean_ratings,
                               encode_ids, split_by_time, check_split, build_matrix)

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
RAW = ROOT / "data" / "raw" / "ml-latest-small"
MIN_RATING_PER_FILM = 20


def download():
    if (RAW / "ratings.csv").exists():
        return
    data = urllib.request.urlopen(URL).read()
    zipfile.ZipFile(io.BytesIO(data)).extractall(ROOT / "data" / "raw")


def run():
    download()
    r = pd.read_csv(RAW / "ratings.csv").rename(columns={"userId": "user_id", "movieId": "item_id"})
    m = pd.read_csv(RAW / "movies.csv").rename(columns={"movieId": "item_id"})

    r["rating"] = np.clip(np.ceil(r["rating"]), 1, 5)           # 0.5 -> 1, 3.5 -> 4
    m["genres"] = m["genres"].replace("(no genres listed)", "")

    jumlah = r.groupby("item_id")["rating"].transform("size")    # buang film yang jarang dinilai
    r = r[jumlah >= MIN_RATING_PER_FILM]
    m = m[m["item_id"].isin(r["item_id"])].reset_index(drop=True)

    kualitas = check_quality(r, m)
    ratings, user_ids, item_ids = encode_ids(clean_ratings(r), m)
    train, val, test = split_by_time(ratings)
    check_split(train, val, test)
    matrix = build_matrix(train, len(user_ids), len(item_ids))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    val.to_csv(OUT_DIR / "val.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)
    m.to_csv(OUT_DIR / "movies.csv", index=False)
    np.savez_compressed(OUT_DIR / "train_matrix.npz",
                        matrix=matrix, user_ids=user_ids, item_ids=item_ids)
    ringkasan = {"n_users": len(user_ids), "n_items": len(item_ids), "n_ratings": len(ratings),
                 "n_train": len(train), "n_val": len(val), "n_test": len(test),
                 "kualitas_data": kualitas}
    (OUT_DIR / "summary.json").write_text(json.dumps(ringkasan, indent=2))
    return ringkasan


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
