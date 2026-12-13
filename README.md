# CineMatch — Movie Recommendation System

CineMatch is a MovieLens 100K movie recommender built with Python and Streamlit.

## Features
- Dashboard for dataset statistics and rating distribution.
- Personalized Top-K recommendations with User-Based CF, Item-Based CF, and Matrix Factorization (TruncatedSVD).
- Offline evaluation: RMSE, Precision@10, Recall@10.
- New-user cold-start flow using initial movie ratings and weighted-popularity fallback.
- Movie Explorer with title and genre filters.

## Dataset
MovieLens 100K: 943 users, 1,682 movies, and 100,000 ratings. The project uses a chronological per-user train/validation/test split.

## Run in Google Colab
1. Upload and extract `CineMatch.zip`.
2. Install dependencies:
   ```python
   %cd /content/CineMatch
   !pip install -r requirements.txt
   ```
3. Generate the SVD artifact and offline test metrics:
   ```python
   !python -m src.train_and_evaluate
   ```
4. Start the web application:
   ```python
   !streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true --server.enableCORS false --server.enableXsrfProtection false > /content/streamlit.log 2>&1 &
   ```
5. Open the app:
   ```python
   from google.colab import output
   output.serve_kernel_port_as_iframe(8501)
   ```

## Run locally
```bash
pip install -r requirements.txt
python -m src.train_and_evaluate
streamlit run app.py
```

## Evaluation protocol
- RMSE is computed on the held-out test ratings.
- For ranking metrics, test ratings >= 4 are treated as relevant.
- Precision@10 = relevant recommended items / 10.
- Recall@10 = relevant recommended items retrieved / all relevant held-out items for that user.
- The recommendation candidates exclude items already rated in the training matrix.

## Important notes
- The SVD implementation in the application uses scikit-learn `TruncatedSVD` on a user-mean-centered sparse interaction matrix. It is a matrix-factorization baseline and does not require `scikit-surprise`.
- Cold-start recommendations for a new user use selected initial ratings with Item-Based CF. Weighted popularity is used as a fallback.
- MovieLens 100K has limited metadata; this project does not provide live movie posters or streaming availability.
