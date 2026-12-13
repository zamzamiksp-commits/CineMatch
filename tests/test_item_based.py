"""Pengujian Item-Based CF. Matriks kecil di sini hanya untuk menguji rumus."""
import json

import numpy as np
import pandas as pd
import pytest

from src import item_based as ib

X = np.nan
R = np.array([
    [5, 4, X, X, X],
    [4, 5, 4, 1, X],
    [5, 5, 5, 2, X],
    [1, 2, 1, 5, X],
], dtype=np.float32)


def cos(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def test_cosine_antar_film():
    sim = ib.item_similarity(R, "cosine", shrinkage=0)
    assert sim[0, 1] == pytest.approx(cos([5, 4, 5, 1], [4, 5, 5, 2]))
    assert np.allclose(sim, sim.T) and np.all(np.diag(sim) == 0)
    assert np.all(sim[4] == 0)  # film tanpa rating


def test_adjusted_cosine_mengurangi_rata_rata_pengguna():
    sim = ib.item_similarity(R, "adjusted", shrinkage=0)
    d = np.nan_to_num(R - np.nanmean(R, axis=1, keepdims=True))
    assert sim[0, 3] == pytest.approx(cos(d[:, 0], d[:, 3]))
    assert sim[0, 3] < 0


def test_shrinkage_mengecilkan_sesuai_jumlah_pengguna_bersama():
    a = ib.item_similarity(R, "cosine", shrinkage=0)
    b = ib.item_similarity(R, "cosine", shrinkage=10)
    assert b[0, 2] == pytest.approx(a[0, 2] * 3 / 13)


def test_prediksi_rata_rata_berbobot():
    model = ib.ItemBasedCF(k=10, shrinkage=0).fit(R)
    pred, jumlah = model.predict_user(0)
    s = model.similarity[2, [0, 1]]
    assert pred[2] == pytest.approx((s[0] * 5 + s[1] * 4) / s.sum(), rel=1e-5)
    assert jumlah[2] == 2
    assert pred[4] == pytest.approx(4.5) and jumlah[4] == 0  # fallback rata-rata


def test_k_dan_pilihan_item():
    model = ib.ItemBasedCF(k=1, shrinkage=0).fit(R)
    pred, jumlah = model.predict_user(0, items=[2, 3])
    assert len(pred) == 2 and jumlah.max() == 1


def test_rekomendasi_dan_alasan():
    model = ib.ItemBasedCF(k=10, shrinkage=0).fit(R)
    hasil = model.recommend(0, n=10, min_neighbors=1)
    assert sorted(hasil.item_idx) == [2, 3]
    alasan = model.explain(0, 2)
    assert set(alasan.item_idx) == {0, 1}
    assert alasan.kemiripan.is_monotonic_decreasing


def test_pengguna_baru_tanpa_latih_ulang():
    model = ib.ItemBasedCF(k=10, shrinkage=0).fit(R)
    hasil = model.recommend_new_user({0: 5, 1: 4}, n=5, min_neighbors=1)
    assert sorted(hasil.item_idx) == [2, 3]


def test_tune_dan_simpan(tmp_path):
    val = pd.DataFrame({"user_idx": [0, 0], "item_idx": [2, 3], "rating": [5, 2]})
    model, tabel = ib.tune(R, val, ks=[1, 10], shrinkages=[0], metrics=["cosine", "adjusted"])
    assert len(tabel) == 4
    assert ib.rmse(model, val) == pytest.approx(tabel.rmse_val.min())
    ib.save(model, tabel, tmp_path)
    assert json.loads((tmp_path / "item_based.json").read_text())["metric"] == model.metric
