# Laporan Proyek CineMatch

## 1. Ringkasan
CineMatch adalah sistem rekomendasi film berbasis collaborative filtering dengan dataset MovieLens 100K. Sistem menghasilkan rekomendasi Top-K dan menyediakan evaluasi offline.

## 2. Dataset
| Komponen | Jumlah |
|---|---:|
| Pengguna | 943 |
| Film | 1.682 |
| Rating | 100.000 |
| Training | 70.771 |
| Validasi | 9.596 |
| Testing | 19.633 |
| Sparsity matriks | 93,7% |

Pembagian data dilakukan secara kronologis per pengguna. Data test dipisahkan dari training dan validasi.

## 3. Algoritma
1. **User-Based Collaborative Filtering** — menggunakan kemiripan Pearson antar pengguna.
2. **Item-Based Collaborative Filtering** — menggunakan kemiripan cosine/adjusted cosine antar film.
3. **Matrix Factorization (TruncatedSVD)** — memfaktorkan matriks interaksi yang telah dikurangi rata-rata rating per pengguna. Implementasi runtime menggunakan scikit-learn dan tidak memerlukan scikit-surprise.

## 4. Evaluasi Offline
Evaluasi berikut dihitung pada test set. Rating >= 4 diperlakukan sebagai item relevan untuk metrik ranking.

| Model | RMSE | Precision@10 | Recall@10 |
|---|---:|---:|---:|
| User-Based CF | 1.0234 | 0.0032 | 0.0037 |
| Item-Based CF | 1.0605 | 0.0144 | 0.0094 |
| Matrix Factorization (SVD) | 1.1424 | 0.0635 | 0.0712 |

**Interpretasi:** RMSE lebih rendah menunjukkan prediksi rating lebih dekat dengan rating aktual. Precision@10 dan Recall@10 lebih tinggi menunjukkan kualitas ranking Top-10 yang lebih baik. Pada hasil ini User-Based CF memiliki RMSE terendah, sedangkan TruncatedSVD memiliki Precision@10 dan Recall@10 tertinggi. Tidak ada satu model yang terbaik pada seluruh metrik.

## 5. Cold Start
Untuk pengguna baru, aplikasi meminta pengguna memilih film yang disukai dan memberi rating awal. Item-Based CF mencoba menyusun rekomendasi berdasarkan kemiripan film. Jika dukungan kemiripan tidak cukup, aplikasi menampilkan fallback weighted popularity.

Film tanpa rating training juga perlu ditangani dengan fallback popularitas karena collaborative filtering tidak memiliki cukup sinyal interaksi untuk film tersebut.

## 6. Fitur Aplikasi
- Dashboard statistik dataset dan distribusi rating.
- Rekomendasi Top-5, Top-10, dan Top-20.
- Pemilihan User-Based CF, Item-Based CF, atau TruncatedSVD.
- Perbandingan RMSE, Precision@10, dan Recall@10.
- Cold-start flow untuk pengguna baru.
- Pencarian film berdasarkan judul dan genre.

## 7. Batasan
- Dataset MovieLens 100K relatif kecil dan lama; hasil tidak mewakili katalog film terkini.
- Rating eksplisit tidak selalu sama dengan preferensi tontonan nyata.
- Evaluasi ranking sensitif terhadap ambang relevansi (rating >= 4) dan definisi kandidat.
- Precision@10/Recall@10 adalah evaluasi offline, bukan jaminan kepuasan pengguna.
- Metadata poster, sinopsis lengkap, dan ketersediaan streaming tidak disediakan oleh dataset ini.

## 8. Reproduksibilitas
Jalankan `python -m src.train_and_evaluate` untuk membangun artefak TruncatedSVD dan menghitung ulang metrik test. Hasil disimpan ke `results/model_comparison.csv`.
