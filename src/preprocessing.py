"""CineMatch - Tahap 2: preprocessing dan pembagian data MovieLens 100K.

Jalankan dari folder CineMatch:  python -m src.preprocessing
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "ml-100k"
OUT_DIR = ROOT / "data" / "processed"
KOLOM_RATING = ["user_id", "item_id", "rating", "timestamp"]


# ---------- 1. Membaca data ----------
def load_ratings(folder):
    """u.data: dipisah tab, tanpa header."""
    return pd.read_csv(Path(folder) / "u.data", sep="\t", names=KOLOM_RATING)


def load_genre_names(folder):
    """u.genre: baris 'nama|id'."""
    g = pd.read_csv(Path(folder) / "u.genre", sep="|", names=["genre", "id"])
    return g.sort_values("id")["genre"].tolist()


def load_movies(folder):
    """u.item: dipisah '|', encoding latin-1, diakhiri 19 kolom genre (0/1)."""
    genre = load_genre_names(folder)
    kolom = ["item_id", "title", "release_date", "video_release_date", "imdb_url"] + genre
    movies = pd.read_csv(Path(folder) / "u.item", sep="|", names=kolom, encoding="latin-1")
    movies["genres"] = movies[genre].apply(
        lambda baris: "|".join(g for g in genre if baris[g] == 1), axis=1
    )
    return movies


# ---------- 2. Pemeriksaan dan pembersihan ----------
def check_quality(ratings, movies):
    """Melaporkan masalah data tanpa mengubahnya."""
    return {
        "missing_rating": int(ratings.isna().sum().sum()),
        "duplikat_baris": int(ratings.duplicated().sum()),
        "duplikat_user_film": int(ratings.duplicated(["user_id", "item_id"]).sum()),
        "rating_di_luar_1_5": int((~ratings["rating"].dropna().between(1, 5)).sum()),
        "film_tidak_dikenal": int((~ratings["item_id"].isin(movies["item_id"])).sum()),
        "judul_kembar": int(movies["title"].duplicated().sum()),
        "missing_info_film": {k: int(v) for k, v in movies.isna().sum().items() if v > 0},
    }


def clean_ratings(ratings):
    """Buang baris kosong, rating tidak valid, dan duplikat (ambil yang terbaru)."""
    bersih = ratings.dropna(subset=KOLOM_RATING)
    bersih = bersih[bersih["rating"].between(1, 5)]
    bersih = bersih.sort_values("timestamp", kind="stable")
    bersih = bersih.drop_duplicates(["user_id", "item_id"], keep="last")
    return bersih.astype("int64").sort_values(["user_id", "item_id"]).reset_index(drop=True)


# ---------- 3. Encoding ----------
def encode_ids(ratings, movies):
    """Memetakan ID asli ke indeks 0..n-1 (tidak memakai nilai rating)."""
    user_ids = np.sort(ratings["user_id"].unique())
    item_ids = np.sort(movies["item_id"].unique())
    ratings = ratings.assign(
        user_idx=pd.Index(user_ids).get_indexer(ratings["user_id"]),
        item_idx=pd.Index(item_ids).get_indexer(ratings["item_id"]),
    )
    if (ratings["item_idx"] < 0).any():
        raise ValueError("Ada rating untuk film yang tidak ada di u.item")
    return ratings, user_ids, item_ids


# ---------- 4. Pembagian data ----------
def split_by_time(ratings, val_frac=0.1, test_frac=0.2):
    """Per pengguna: terlama -> train, berikutnya -> validasi, terbaru -> test."""
    urut = ratings.sort_values(["user_id", "timestamp", "item_id"]).reset_index(drop=True)
    per_user = urut.groupby("user_id")
    posisi = per_user.cumcount()
    jumlah = per_user["item_id"].transform("size")
    n_test = (jumlah * test_frac).astype(int)
    n_val = (jumlah * val_frac).astype(int)
    mulai_test = jumlah - n_test
    mulai_val = mulai_test - n_val
    train = urut[posisi < mulai_val]
    val = urut[(posisi >= mulai_val) & (posisi < mulai_test)]
    test = urut[posisi >= mulai_test]
    return train, val, test


def check_split(train, val, test):
    """Menghentikan proses bila ada data leakage."""
    semua = pd.concat([train, val, test])
    if semua.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Leakage: pasangan user-film muncul di lebih dari satu bagian")
    for awal, akhir in [(train, val), (val, test), (train, test)]:
        batas = pd.concat(
            [awal.groupby("user_id")["timestamp"].max(),
             akhir.groupby("user_id")["timestamp"].min()],
            axis=1, join="inner", keys=["maks", "min"],
        )
        if (batas["maks"] > batas["min"]).any():
            raise ValueError("Leakage: data lama berisi rating yang lebih baru")


# ---------- 5. Matriks dan analisis genre ----------
def build_matrix(ratings, n_users, n_items):
    """Matriks user-item; NaN berarti belum dinilai (bukan rating 0)."""
    matrix = np.full((n_users, n_items), np.nan, dtype=np.float32)
    matrix[ratings["user_idx"], ratings["item_idx"]] = ratings["rating"]
    return matrix


def genre_summary(ratings, movies):
    """Jumlah film, jumlah rating, dan rata-rata rating per genre."""
    pecah = movies[["item_id", "genres"]].assign(genre=movies["genres"].str.split("|"))
    pecah = pecah.explode("genre")
    gabung = pecah.merge(ratings[["item_id", "rating"]], on="item_id", how="left")
    hasil = gabung.groupby("genre").agg(
        jumlah_film=("item_id", "nunique"),
        jumlah_rating=("rating", "count"),
        rata_rating=("rating", "mean"),
    )
    return hasil.sort_values("jumlah_rating", ascending=False).round(2)


# ---------- 6. Menjalankan seluruh proses ----------
def run(raw_dir=RAW_DIR, out_dir=OUT_DIR):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    if not (raw_dir / "u.data").exists():
        raise FileNotFoundError(f"u.data tidak ada di {raw_dir}. Jalankan Tahap 1 dulu.")

    mentah, movies = load_ratings(raw_dir), load_movies(raw_dir)
    kualitas = check_quality(mentah, movies)
    ratings, user_ids, item_ids = encode_ids(clean_ratings(mentah), movies)
    train, val, test = split_by_time(ratings)
    check_split(train, val, test)
    matrix = build_matrix(train, len(user_ids), len(item_ids))

    n_users, n_items = len(user_ids), len(item_ids)
    ringkasan = {
        "n_users": n_users,
        "n_items": n_items,
        "n_ratings": len(ratings),
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "sparsity": round(1 - len(ratings) / (n_users * n_items), 4),
        "film_tanpa_rating_train": int(np.isnan(matrix).all(axis=0).sum()),
        "rating_test_pada_film_cold": int((~test["item_id"].isin(train["item_id"])).sum()),
        "user_tanpa_film_relevan_di_test": n_users
        - int(test.loc[test["rating"] >= 4, "user_id"].nunique()),
        "kualitas_data": kualitas,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    movies.to_csv(out_dir / "movies.csv", index=False)
    np.savez_compressed(out_dir / "train_matrix.npz",
                        matrix=matrix, user_ids=user_ids, item_ids=item_ids)
    (out_dir / "summary.json").write_text(json.dumps(ringkasan, indent=2))
    return ringkasan


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
    print("\nRingkasan genre (dari data training):")
    print(genre_summary(pd.read_csv(OUT_DIR / "train.csv"),
                        pd.read_csv(OUT_DIR / "movies.csv")).to_string())
