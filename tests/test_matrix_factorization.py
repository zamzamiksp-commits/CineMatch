"""Pengujian SVD. Matriks acak kecil di sini hanya untuk menguji logika kode."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("surprise")
from src import matrix_factorization as mf


def matriks_uji():
    g = np.random.default_rng(1)
    m = np.where(g.random((30, 40)) < 0.4, g.integers(1, 6, (30, 40)), np.nan).astype(np.float32)
    m[:, 39] = np.nan  # film tanpa rating
    return m


@pytest.fixture(scope="module")
def model():
    return mf.SVDModel(n_factors=5, n_epochs=10).fit(matriks_uji())


def test_prediksi_numpy_sama_dengan_surprise(model):
    pred, _ = model.predict_user(3, clip=False)
    for item in (0, 7, 20):
        asli = model.algo.predict(3, item, clip=False).est
        assert pred[item] == pytest.approx(asli, abs=1e-6)


def test_film_tanpa_rating_hanya_memakai_bias_pengguna(model):
    pred, jumlah = model.predict_user(3, items=[39], clip=False)
    assert jumlah[0] == 0
    assert pred[0] == pytest.approx(model.mu + model.bu[3])


def test_rekomendasi_tanpa_film_yang_sudah_dinilai(model):
    hasil = model.recommend(3, n=10, min_ratings=1)
    sudah = set(np.flatnonzero(~np.isnan(matriks_uji()[3])))
    assert len(hasil) == 10 and not sudah & set(hasil.item_idx)
    assert 39 not in set(hasil.item_idx)
    assert hasil.prediksi.between(1, 5).all()


def test_explain_hanya_dari_film_yang_pernah_dinilai(model):
    item = int(model.recommend(3, n=1, min_ratings=1).item_idx[0])
    alasan = model.explain(3, item)
    assert set(alasan.item_idx) <= set(np.flatnonzero(~np.isnan(matriks_uji()[3])))
    assert alasan.kemiripan.is_monotonic_decreasing


def test_model_tersimpan_bisa_dimuat_tanpa_surprise(model, tmp_path):
    mf.save(model, pd.DataFrame([{"rmse_val": 1.0}]), tmp_path)
    muat = mf.load(matriks_uji(), tmp_path)
    assert muat.algo is None
    assert np.allclose(muat.predict_user(3)[0], model.predict_user(3)[0])
    assert json.loads((tmp_path / "svd.json").read_text())["n_factors"] == 5


def test_hasil_dapat_diulang(model):
    lagi = mf.SVDModel(n_factors=5, n_epochs=10).fit(matriks_uji())
    assert np.allclose(lagi.qi, model.qi)


def test_tune_memilih_rmse_terkecil():
    val = pd.DataFrame({"user_idx": [0, 1], "item_idx": [1, 2], "rating": [4, 2]})
    terbaik, tabel = mf.tune(matriks_uji(), val, factors=[2, 5], epochs=[5], regs=[0.1])
    assert len(tabel) == 2
    assert mf.rmse(terbaik, val) == pytest.approx(tabel.rmse_val.min())
