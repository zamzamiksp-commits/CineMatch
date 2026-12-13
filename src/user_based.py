"""CineMatch - Tahap 3: User-Based Collaborative Filtering (Pearson).

Jalankan dari folder CineMatch:  python -m src.user_based --user 1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"


# ---------- 1. Kemiripan antar pengguna ----------
def pearson_similarity(matrix, min_common=3):
    """Korelasi Pearson tiap pasangan pengguna, hanya pada film yang sama-sama dinilai."""
    ada = (~np.isnan(matrix)).astype(np.float64)
    r = np.nan_to_num(matrix).astype(np.float64)

    n = ada @ ada.T                      # jumlah film bersama
    sum_x = r @ ada.T                    # jumlah rating u pada film bersama v
    sum_xx = (r * r) @ ada.T
    sum_xy = r @ r.T

    with np.errstate(divide="ignore", invalid="ignore"):
        kov = sum_xy - sum_x * sum_x.T / n
        var = sum_xx - sum_x ** 2 / n
        sim = kov / np.sqrt(var * var.T)

    valid = (n >= min_common) & (var > 1e-9) & (var.T > 1e-9)
    sim = np.where(valid, np.clip(sim, -1, 1), 0.0)
    np.fill_diagonal(sim, 0.0)           # pengguna bukan tetangga dirinya sendiri
    return sim


# ---------- 2. Model ----------
class UserBasedCF:
    def __init__(self, k=40, min_common=3):
        self.k = k
        self.min_common = min_common

    def fit(self, matrix, similarity=None):
        self.ada = ~np.isnan(matrix)
        jumlah = self.ada.sum(axis=1)
        total = np.nansum(matrix, axis=1)
        global_mean = float(np.nanmean(matrix))
        self.mean = np.where(jumlah > 0, total / np.maximum(jumlah, 1), global_mean)
        self.deviasi = np.where(self.ada, matrix - self.mean[:, None], 0.0)
        self.matrix = matrix
        self.similarity = (pearson_similarity(matrix, self.min_common)
                           if similarity is None else similarity)
        return self

    def _tetangga(self, u):
        """Pengguna berkemiripan positif, urut dari yang paling mirip."""
        s = self.similarity[u]
        urut = np.argsort(-s, kind="stable")
        return urut[s[urut] > 0]

    def predict_user(self, u, clip=True):
        """Prediksi semua film untuk satu pengguna.

        Untuk tiap film dipakai maksimal k tetangga termirip YANG SUDAH menilai film itu.
        """
        urut = self._tetangga(u)
        ada = self.ada[urut]
        pakai = ada & (np.cumsum(ada, axis=0) <= self.k)
        bobot = pakai * self.similarity[u, urut][:, None]
        total_bobot = bobot.sum(axis=0)
        pembilang = (bobot * self.deviasi[urut]).sum(axis=0)
        koreksi = np.divide(pembilang, total_bobot,
                            out=np.zeros_like(pembilang), where=total_bobot > 0)
        pred = self.mean[u] + koreksi
        if clip:
            pred = np.clip(pred, 1, 5)
        return pred, pakai.sum(axis=0)

    def recommend(self, u, n=10, min_neighbors=5):
        """Top-N film yang belum dinilai dan didukung cukup banyak tetangga."""
        mentah, jumlah = self.predict_user(u, clip=False)
        kandidat = np.flatnonzero(~self.ada[u] & (jumlah >= min_neighbors))
        # urut: prediksi tertinggi, lalu pendukung terbanyak
        urut = np.lexsort((-jumlah[kandidat], -mentah[kandidat]))
        pilih = kandidat[urut][:n]
        return pd.DataFrame({
            "item_idx": pilih,
            "prediksi": np.clip(mentah[pilih], 1, 5),
            "jumlah_tetangga": jumlah[pilih],
        })

    def explain(self, u, item, top=5):
        """Tetangga yang menjadi dasar prediksi sebuah film."""
        urut = self._tetangga(u)
        urut = urut[self.ada[urut, item]][: min(top, self.k)]
        return pd.DataFrame({
            "user_idx": urut,
            "kemiripan": self.similarity[u, urut],
            "rating": self.matrix[urut, item],
        })


# ---------- 3. Evaluasi validasi dan pemilihan parameter ----------
def rmse(model, data):
    """RMSE pada tabel berkolom user_idx, item_idx, rating."""
    error = []
    for u, baris in data.groupby("user_idx"):
        pred, _ = model.predict_user(u)
        error.append(baris["rating"].to_numpy() - pred[baris["item_idx"].to_numpy()])
    return float(np.sqrt(np.mean(np.concatenate(error) ** 2)))


def tune(train_matrix, val, ks=(20, 40, 60), min_commons=(3, 5, 10)):
    """Mencoba semua kombinasi; dipilih yang RMSE validasinya terkecil."""
    hasil, terbaik, skor_terbaik = [], None, np.inf
    for m in min_commons:
        sim = pearson_similarity(train_matrix, m)
        for k in ks:
            model = UserBasedCF(k, m).fit(train_matrix, similarity=sim)
            skor = rmse(model, val)
            hasil.append({"k": k, "min_common": m, "rmse_val": skor})
            if skor < skor_terbaik:
                terbaik, skor_terbaik = model, skor
    return terbaik, pd.DataFrame(hasil)


def save(model, tabel, folder=MODEL_DIR):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "user_based.npz",
                        similarity=model.similarity.astype(np.float32))
    info = {"k": model.k, "min_common": model.min_common,
            "tuning": tabel.to_dict("records")}
    (folder / "user_based.json").write_text(json.dumps(info, indent=2))


# ---------- 4. Menjalankan ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=int, default=1, help="user_id asli (1-943)")
    user_id = parser.parse_args().user

    berkas = np.load(DATA_DIR / "train_matrix.npz")
    matrix, user_ids = berkas["matrix"], berkas["user_ids"]
    item_ids = berkas["item_ids"]
    val = pd.read_csv(DATA_DIR / "val.csv")
    movies = pd.read_csv(DATA_DIR / "movies.csv").set_index("item_id")
    if user_id not in user_ids:
        raise SystemExit(f"user_id {user_id} tidak ditemukan")

    model, tabel = tune(matrix, val)
    save(model, tabel)

    dasar = UserBasedCF(min_common=model.min_common).fit(matrix, np.zeros_like(model.similarity))
    print("Hasil tuning:\n", tabel.round(4).to_string(index=False))
    print(f"\nTerbaik: k={model.k}, min_common={model.min_common}")
    print(f"RMSE validasi User-Based CF : {rmse(model, val):.4f}")
    print(f"RMSE validasi rata-rata user: {rmse(dasar, val):.4f}  (pembanding)")

    u = int(np.flatnonzero(user_ids == user_id)[0])
    rek = model.recommend(u, n=10)
    info = movies.loc[item_ids[rek["item_idx"]], ["title", "genres"]].reset_index(drop=True)
    print(f"\nTop-10 untuk pengguna {user_id}:")
    if rek.empty:
        print("Tidak ada film dengan cukup tetangga untuk direkomendasikan.")
        return
    print(pd.concat([info, rek[["prediksi", "jumlah_tetangga"]].round(2)], axis=1).to_string(index=False))


if __name__ == "__main__":
    main()
