# Panduan Google Colab

Jalankan setiap bagian dalam cell terpisah setelah mengunggah `CineMatch.zip` ke Colab.

```python
from google.colab import files
uploaded = files.upload()  # pilih CineMatch.zip
```

```python
!unzip -q -o CineMatch.zip -d /content/
%cd /content/CineMatch
!pip install -r requirements.txt
```

Bangun model SVD runtime dan evaluasi offline:

```python
!python -m src.train_and_evaluate
```

Jalankan tes:

```python
!python -m pytest tests/ -q
```

Jalankan aplikasi Streamlit:

```python
!streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true --server.enableCORS false --server.enableXsrfProtection false > /content/streamlit.log 2>&1 &
```

Buka aplikasi:

```python
from google.colab import output
output.serve_kernel_port_as_iframe(8501)
```

Jika runtime Colab terputus, jalankan ulang cell ekstraksi, instalasi, training/evaluasi (jika artefak SVD belum ada), dan Streamlit.
