"""Pengujian User-Based CF. Matriks kecil di sini hanya untuk menguji rumus."""
import json

import numpy as np
import pandas as pd
import pytest

from src import user_based as ub

X = np.nan
R = np.array([
    [5, 3, 4, X, X],
    [4, 2, 3, 5, X],
    [5, 3, 5, 4, 2],
    [1, 5, 2, 1, X],
], dtype=np.float32)


def test_pearson_sama_dengan_numpy_pada_film_bersama():
    sim = ub.pearson_similarity(R, min_common=2)
    harapan = np.corrcoef([5, 3, 5, 4], [4, 2, 3, 5])[0, 1]
    assert sim[2, 1] == pytest.approx(harapan)
    assert sim[1, 2] == pytest.approx(harapan)
    assert np.all(np.diag(sim) == 0)


def test_min_common_memutus_kemiripan():
    assert ub.pearson_similarity(R, min_common=4)[0].tolist() == [0, 0, 0, 0]


def test_prediksi_sesuai_rumus():
    model = ub.UserBasedCF(k=10, min_common=2).fit(R)
    pred, jumlah = model.predict_user(0)
    s1, s2 = model.similarity[0, 1], model.similarity[0, 2]
    harapan = 4 + (s1 * (5 - 3.5) + s2 * (4 - 3.8)) / (s1 + s2)
    assert pred[3] == pytest.approx(harapan, rel=1e-5)
    assert jumlah[3] == 2  # pengguna 3 berkorelasi negatif, tidak dipakai


def test_k_membatasi_jumlah_tetangga():
    _, jumlah = ub.UserBasedCF(k=1, min_common=2).fit(R).predict_user(0)
    assert jumlah.max() == 1


def test_tanpa_tetangga_memakai_rata_rata_pengguna():
    pred, jumlah = ub.UserBasedCF(k=10, min_common=5).fit(R).predict_user(0)
    assert np.all(jumlah == 0) and np.allclose(pred, 4)


def test_rekomendasi_tidak_memuat_film_yang_sudah_dinilai():
    model = ub.UserBasedCF(k=10, min_common=2).fit(R)
    hasil = model.recommend(0, n=10, min_neighbors=1)
    assert sorted(hasil.item_idx) == [3, 4]
    assert model.recommend(0, n=10, min_neighbors=2).item_idx.tolist() == [3]
    assert hasil.prediksi.between(1, 5).all()


def test_explain_menampilkan_tetangga():
    model = ub.UserBasedCF(k=10, min_common=2).fit(R)
    alasan = model.explain(0, 3)
    assert set(alasan.user_idx) == {1, 2}
    assert alasan.kemiripan.is_monotonic_decreasing


def test_tune_memilih_rmse_terkecil_dan_menyimpan(tmp_path):
    val = pd.DataFrame({"user_idx": [0, 0], "item_idx": [3, 4], "rating": [5, 2]})
    model, tabel = ub.tune(R, val, ks=[1, 10], min_commons=[2])
    assert len(tabel) == 2
    assert ub.rmse(model, val) == pytest.approx(tabel.rmse_val.min())
    ub.save(model, tabel, tmp_path)
    assert (tmp_path / "user_based.npz").exists()
    info = json.loads((tmp_path / "user_based.json").read_text())
    assert info["k"] == model.k
