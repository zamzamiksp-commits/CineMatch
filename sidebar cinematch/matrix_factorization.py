"""CineMatch - Tahap 5: Matrix Factorization (SVD dari scikit-surprise).

Training memakai scikit-surprise. Prediksi memakai NumPy saja, sehingga
aplikasi Streamlit tidak perlu memasang scikit-surprise.

Jalankan dari folder CineMatch:  python -m src.matrix_factorization --user 1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"


# ---------- 1. Model ----------
class SVDModel:
    """Prediksi: mu + b_u + b_i + q_i . p_u"""

    def __init__(self, n_factors=50, n_epochs=20, reg=0.1, lr=0.005, seed=42):
        self.n_factors, self.n_epochs = n_factors, n_epochs
        self.reg, self.lr, self.seed = reg, lr, seed
        self.algo = None

    def _siapkan(self, matrix):
        self.matrix = matrix
        self.ada = ~np.isnan(matrix)
        self.jumlah_rating = self.ada.sum(axis=0)

    def fit(self, matrix):
        from surprise import SVD, Dataset, Reader   # hanya perlu saat training

        self._siapkan(matrix)
        u, i = np.nonzero(self.ada)
        data = pd.DataFrame({"u": u, "i": i, "r": matrix[u, i]})
        trainset = Dataset.load_from_df(data, Reader(rating_scale=(1, 5))).build_full_trainset()
        self.algo = SVD(n_factors=self.n_factors, n_epochs=self.n_epochs,
                        lr_all=self.lr, reg_all=self.reg,
                        random_state=self.seed).fit(trainset)

        # susun ulang dari urutan internal surprise ke urutan indeks matriks
        n_users, n_items = matrix.shape
        self.mu = float(trainset.global_mean)
        self.bu, self.bi = np.zeros(n_users), np.zeros(n_items)
        self.pu = np.zeros((n_users, self.n_factors))
        self.qi = np.zeros((n_items, self.n_factors))
        for dalam in trainset.all_users():
            asli = trainset.to_raw_uid(dalam)
            self.bu[asli], self.pu[asli] = self.algo.bu[dalam], self.algo.pu[dalam]
        for dalam in trainset.all_items():
            asli = trainset.to_raw_iid(dalam)
            self.bi[asli], self.qi[asli] = self.algo.bi[dalam], self.algo.qi[dalam]
        return self

    def predict_user(self, u, items=None, clip=True):
        items = np.arange(self.matrix.shape[1]) if items is None else np.asarray(items)
        pred = self.mu + self.bu[u] + self.bi[items] + self.qi[items] @ self.pu[u]
        if clip:
            pred = np.clip(pred, 1, 5)
        return pred, self.jumlah_rating[items]

    def recommend(self, u, n=10, min_ratings=5):
        mentah, jumlah = self.predict_user(u, clip=False)
        kandidat = np.flatnonzero(~self.ada[u] & (jumlah >= min_ratings))
        pilih = kandidat[np.argsort(-mentah[kandidat], kind="stable")][:n]
        return pd.DataFrame({"item_idx": pilih,
                             "prediksi": np.clip(mentah[pilih], 1, 5),
                             "jumlah_rating": jumlah[pilih]})

    def explain(self, u, item, top=5):
        """Film yang pernah dinilai pengguna dan terdekat di ruang faktor laten.

        Ini penjelasan pendekatan: faktor laten tidak punya arti langsung.
        """
        rated = np.flatnonzero(self.ada[u])
        norma = np.linalg.norm(self.qi[rated], axis=1) * np.linalg.norm(self.qi[item])
        sim = np.divide(self.qi[rated] @ self.qi[item], norma,
                        out=np.zeros(len(rated)), where=norma > 0)
        urut = np.argsort(-sim, kind="stable")[:top]
        return pd.DataFrame({"item_idx": rated[urut], "kemiripan": sim[urut],
                             "rating": self.matrix[u, rated[urut]]})


# ---------- 2. Validasi, tuning, simpan, muat ----------
def rmse(model, data):
    error = []
    for u, baris in data.groupby("user_idx"):
        pred, _ = model.predict_user(u, items=baris["item_idx"].to_numpy())
        error.append(baris["rating"].to_numpy() - pred)
    return float(np.sqrt(np.mean(np.concatenate(error) ** 2)))


def tune(train_matrix, val, factors=(20, 50, 100), epochs=(20, 30), regs=(0.05, 0.1)):
    hasil, terbaik, skor_terbaik = [], None, np.inf
    for f in factors:
        for e in epochs:
            for reg in regs:
                model = SVDModel(f, e, reg).fit(train_matrix)
                skor = rmse(model, val)
                hasil.append({"n_factors": f, "n_epochs": e, "reg": reg, "rmse_val": skor})
                if skor < skor_terbaik:
                    terbaik, skor_terbaik = model, skor
    return terbaik, pd.DataFrame(hasil)


def save(model, tabel, folder=MODEL_DIR):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "svd.npz", mu=model.mu, bu=model.bu, bi=model.bi,
                        pu=model.pu, qi=model.qi)
    info = {"n_factors": model.n_factors, "n_epochs": model.n_epochs,
            "reg": model.reg, "lr": model.lr, "seed": model.seed,
            "tuning": tabel.to_dict("records")}
    (folder / "svd.json").write_text(json.dumps(info, indent=2))


def load(matrix, folder=MODEL_DIR):
    """Memuat model tersimpan tanpa scikit-surprise."""
    folder = Path(folder)
    info = json.loads((folder / "svd.json").read_text())
    model = SVDModel(**{k: info[k] for k in ("n_factors", "n_epochs", "reg", "lr", "seed")})
    model._siapkan(matrix)
    berkas = np.load(folder / "svd.npz")
    model.mu = float(berkas["mu"])
    model.bu, model.bi = berkas["bu"], berkas["bi"]
    model.pu, model.qi = berkas["pu"], berkas["qi"]
    return model


# ---------- 3. Menjalankan ----------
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
    print(f"Data: {matrix.shape[0]} pengguna, {matrix.shape[1]} film, "
          f"{int((~np.isnan(matrix)).sum())} rating training")

    model, tabel = tune(matrix, val)
    save(model, tabel)
    print("Hasil tuning:\n", tabel.round(4).to_string(index=False))
    print(f"\nTerbaik: n_factors={model.n_factors}, n_epochs={model.n_epochs}, reg={model.reg}")
    print(f"RMSE validasi SVD: {rmse(model, val):.4f}")

    u = int(np.flatnonzero(user_ids == user_id)[0])
    rek = model.recommend(u, n=10)
    if rek.empty:
        print("Tidak ada film yang memenuhi syarat.")
        return
    info = judul.loc[item_ids[rek["item_idx"]], ["title", "genres"]].reset_index(drop=True)
    print(f"\nTop-10 untuk pengguna {user_id}:")
    print(pd.concat([info, rek[["prediksi", "jumlah_rating"]].round(2)], axis=1).to_string(index=False))

    pertama = int(rek["item_idx"].iloc[0])
    alasan = model.explain(u, pertama)
    alasan["judul"] = judul.loc[item_ids[alasan["item_idx"]], "title"].to_numpy()
    print(f"\nFilm terdekat dengan '{judul.loc[item_ids[pertama], 'title']}':")
    print(alasan[["judul", "kemiripan", "rating"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
