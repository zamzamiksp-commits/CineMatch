"""Pengujian preprocessing.

Data kecil buatan di bawah HANYA untuk menguji logika kode, bukan data proyek.
test_dataset_asli memakai MovieLens 100K asli dan dilewati bila data belum ada.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import preprocessing as pp

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "ml-100k"


def ratings_uji(n=20, users=(1, 2)):
    return pd.DataFrame(
        [(u, i, 1 + i % 5, 1000 - i) for u in users for i in range(1, n + 1)],
        columns=["user_id", "item_id", "rating", "timestamp"],
    )


@pytest.fixture
def folder_uji(tmp_path):
    ratings_uji().to_csv(tmp_path / "u.data", sep="\t", header=False, index=False)
    (tmp_path / "u.genre").write_text("unknown|0\nAction|1\nComedy|2\n\n")
    baris = [f"{i}|Film {i} é (1995)|01-Jan-1995||http://x|0|{i % 2}|1" for i in range(1, 21)]
    (tmp_path / "u.item").write_text("\n".join(baris) + "\n", encoding="latin-1")
    return tmp_path


def test_load_movies_membaca_latin1_dan_genre(folder_uji):
    movies = pp.load_movies(folder_uji)
    assert movies.loc[0, "title"] == "Film 1 é (1995)"
    assert movies.loc[0, "genres"] == "Action|Comedy"
    assert movies.loc[1, "genres"] == "Comedy"


def test_clean_membuang_duplikat_missing_dan_rating_tidak_valid():
    kotor = pd.DataFrame(
        [(1, 1, 3, 10), (1, 1, 3, 10), (1, 1, 5, 20), (1, 2, 9, 10), (1, 3, None, 10)],
        columns=["user_id", "item_id", "rating", "timestamp"],
    )
    bersih = pp.clean_ratings(kotor)
    assert bersih.values.tolist() == [[1, 1, 5, 20]]


def test_split_70_10_20_urut_waktu_tanpa_tumpang_tindih():
    data = ratings_uji()
    train, val, test = pp.split_by_time(data)
    assert (len(train), len(val), len(test)) == (28, 4, 8)
    pasangan = pd.concat([train, val, test])[["user_id", "item_id"]]
    assert len(pasangan) == len(data) and not pasangan.duplicated().any()
    for u in (1, 2):
        t, v, s = (d[d.user_id == u].timestamp for d in (train, val, test))
        assert t.max() <= v.min() and v.max() <= s.min()


def test_check_split_menolak_kebocoran():
    train, val, test = pp.split_by_time(ratings_uji())
    with pytest.raises(ValueError):
        pp.check_split(pd.concat([train, test.head(1)]), val, test)
    with pytest.raises(ValueError):
        pp.check_split(test, val, train)


def test_matriks_memakai_nan_untuk_belum_dinilai():
    data = pd.DataFrame({"user_idx": [0], "item_idx": [2], "rating": [4]})
    m = pp.build_matrix(data, 2, 3)
    assert m.shape == (2, 3) and m[0, 2] == 4 and np.isnan(m).sum() == 5


def test_run_menyimpan_hasil(folder_uji, tmp_path):
    out = tmp_path / "processed"
    ringkasan = pp.run(folder_uji, out)
    assert ringkasan["n_train"] == 28 and ringkasan["n_items"] == 20
    for nama in ["train.csv", "val.csv", "test.csv", "movies.csv", "train_matrix.npz", "summary.json"]:
        assert (out / nama).exists()
    z = np.load(out / "train_matrix.npz")
    assert (~np.isnan(z["matrix"])).sum() == 28


@pytest.mark.skipif(not (RAW / "u.data").exists(), reason="dataset asli belum diunduh")
def test_dataset_asli(tmp_path):
    r = pp.run(RAW, tmp_path)
    assert (r["n_ratings"], r["n_users"], r["n_items"]) == (100_000, 943, 1682)
    assert r["n_train"] + r["n_val"] + r["n_test"] == 100_000
