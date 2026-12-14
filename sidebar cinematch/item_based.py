"""CineMatch - Tahap 4: Item-Based Collaborative Filtering (Cosine Similarity).

Jalankan dari folder CineMatch:  python -m src.item_based --user 1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"


# ---------- 1. Kemiripan antar film ----------
def item_similarity(matrix, metric="cosine", shrinkage=10):
    """Cosine antar kolom film.

    'adjusted' mengurangi rata-rata tiap pengguna lebih dulu. Shrinkage
    mengecilkan kemiripan yang hanya didukung sedikit pengguna bersama.
    """
    ada = ~np.isnan(matrix)
    nilai = np.nan_to_num(matrix).astype(np.float64)
    if metric == "adjusted":
        rata = nilai.sum(axis=1) / np.maximum(ada.sum(axis=1), 1)
        nilai = np.where(ada, nilai - rata[:, None], 0.0)
    elif metric != "cosine":
        raise ValueError(f"metric tidak dikenal: {metric}")

    sim = cosine_similarity(nilai.T)
    bersama = ada.T.astype(np.float64) @ ada.astype(np.float64)
    sim *= np.divide(bersama, bersama + shrinkage,
                     out=np.zeros_like(bersama), where=bersama > 0)
    np.fill_diagonal(sim, 0.0)
    return sim


# ---------- 2. Model ----------
class ItemBasedCF:
    def __init__(self, k=40, shrinkage=10, metric="cosine"):
        self.k = k
        self.shrinkage = shrinkage
        self.metric = metric

    def fit(self, matrix, similarity=None):
        self.matrix = matrix
        self.ada = ~np.isnan(matrix)
        self.global_mean = float(np.nanmean(matrix))
        self.similarity = (item_similarity(matrix, self.metric, self.shrinkage)
                           if similarity is None else similarity)
        return self

    def predict_ratings(self, rated, ratings, items=None, clip=True):
        """Prediksi dari daftar film yang sudah dinilai (indeks dan ratingnya)."""
        items = np.arange(self.matrix.shape[1]) if items is None else np.asarray(items)
        rated = np.asarray(rated, dtype=int)
        ratings = np.asarray(ratings, dtype=np.float64)
        fallback = ratings.mean() if len(ratings) else self.global_mean

        sim = np.clip(self.similarity[np.ix_(items, rated)], 0, None)
        if len(rated) > self.k:          # simpan k film termirip per baris
            buang = np.argpartition(-sim, self.k - 1, axis=1)[:, self.k:]
            np.put_along_axis(sim, buang, 0.0, axis=1)

        total = sim.sum(axis=1)
        pred = np.divide(sim @ ratings, total,
                         out=np.full(len(items), fallback), where=total > 0)
        if clip:
            pred = np.clip(pred, 1, 5)
        return pred, (sim > 0).sum(axis=1)

    def predict_user(self, u, items=None, clip=True):
        rated = np.flatnonzero(self.ada[u])
        return self.predict_ratings(rated, self.matrix[u, rated], items, clip)

    def _peringkat(self, rated, ratings, n, min_neighbors):
        mentah, jumlah = self.predict_ratings(rated, ratings, clip=False)
        boleh = jumlah >= min_neighbors
        boleh[np.asarray(rated, dtype=int)] = False   # jangan ulang yang sudah ditonton
        kandidat = np.flatnonzero(boleh)
        urut = np.lexsort((-jumlah[kandidat], -mentah[kandidat]))
        pilih = kandidat[urut][:n]
        return pd.DataFrame({"item_idx": pilih,
                             "prediksi": np.clip(mentah[pilih], 1, 5),
                             "jumlah_tetangga": jumlah[pilih]})

    def recommend(self, u, n=10, min_neighbors=5):
        rated = np.flatnonzero(self.ada[u])
        return self._peringkat(rated, self.matrix[u, rated], n, min_neighbors)

    def recommend_new_user(self, rating_baru, n=10, min_neighbors=1):
        """rating_baru: {item_idx: rating}. Dipakai untuk cold start (Tahap 7)."""
        return self._peringkat(list(rating_baru), list(rating_baru.values()), n, min_neighbors)

    def explain(self, u, item, top=5):
        """Film mirip yang pernah dinilai pengguna."""
        rated = np.flatnonzero(self.ada[u])
        sim = self.similarity[item, rated]
        urut = np.argsort(-sim, kind="stable")
        urut = urut[sim[urut] > 0][: min(top, self.k)]
        return pd.DataFrame({"item_idx": rated[urut],
                             "kemiripan": sim[urut],
                             "rating": self.matrix[u, rated[urut]]})


# ---------- 3. Evaluasi validasi dan pemilihan parameter ----------
def rmse(model, data):
    error = []
    for u, baris in data.groupby("user_idx"):
        pred, _ = model.predict_user(u, items=baris["item_idx"].to_numpy())
        error.append(baris["rating"].to_numpy() - pred)
    return float(np.sqrt(np.mean(np.concatenate(error) ** 2)))


def tune(train_matrix, val, ks=(20, 40, 60), shrinkages=(0, 10, 50),
         metrics=("cosine", "adjusted")):
    hasil, terbaik, skor_terbaik = [], None, np.inf
    for metric in metrics:
        for beta in shrinkages:
            sim = item_similarity(train_matrix, metric, beta)
            for k in ks:
                model = ItemBasedCF(k, beta, metric).fit(train_matrix, similarity=sim)
                skor = rmse(model, val)
                hasil.append({"metric": metric, "shrinkage": beta, "k": k, "rmse_val": skor})
                if skor < skor_terbaik:
                    terbaik, skor_terbaik = model, skor
    return terbaik, pd.DataFrame(hasil)


def save(model, tabel, folder=MODEL_DIR):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "item_based.npz",
                        similarity=model.similarity.astype(np.float32))
    info = {"k": model.k, "shrinkage": model.shrinkage, "metric": model.metric,
            "tuning": tabel.to_dict("records")}
    (folder / "item_based.json").write_text(json.dumps(info, indent=2))


# ---------- 4. Menjalankan ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=int, default=1, help="user_id asli (1-943)")
    user_id = parser.parse_args().user

    berkas = np.load(DATA_DIR / "train_matrix.npz")
    matrix, user_ids, item_ids = berkas["matrix"], berkas["user_ids"], berkas["item_ids"]
    val = pd.read_csv(DATA_DIR / "val.csv")
    judul = pd.read_csv(DATA_DIR / "movies.csv").set_index("item_id")
    if user_id not in user_ids:
        raise SystemExit(f"user_id {user_id} tidak ditemukan")

    model, tabel = tune(matrix, val)
    save(model, tabel)
    print("Hasil tuning:\n", tabel.round(4).to_string(index=False))
    print(f"\nTerbaik: metric={model.metric}, shrinkage={model.shrinkage}, k={model.k}")
    print(f"RMSE validasi Item-Based CF: {rmse(model, val):.4f}")

    u = int(np.flatnonzero(user_ids == user_id)[0])
    rek = model.recommend(u, n=10)
    if rek.empty:
        print("Tidak ada film dengan cukup tetangga untuk direkomendasikan.")
        return
    info = judul.loc[item_ids[rek["item_idx"]], ["title", "genres"]].reset_index(drop=True)
    print(f"\nTop-10 untuk pengguna {user_id}:")
    print(pd.concat([info, rek[["prediksi", "jumlah_tetangga"]].round(2)], axis=1).to_string(index=False))

    pertama = int(rek["item_idx"].iloc[0])
    alasan = model.explain(u, pertama)
    alasan["judul"] = judul.loc[item_ids[alasan["item_idx"]], "title"].to_numpy()
    print(f"\nAlasan '{judul.loc[item_ids[pertama], 'title']}' direkomendasikan:")
    print(alasan[["judul", "kemiripan", "rating"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
