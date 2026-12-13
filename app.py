import os
import sys
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from src.runtime_models import (
    load_data, load_cf_models, train_or_load_svd, svd_predict,
    weighted_popularity, evaluate_all
)

st.set_page_config(page_title="CineMatch | Movie Recommender", page_icon="🎬",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at top left,#25203b 0,#11111b 42%,#0d0d14 100%); color:#f4f2fa;}
section[data-testid="stSidebar"] {background:#171522; border-right:1px solid #39324d;}
h1,h2,h3 {color:#f7f4ff;}
div[data-testid="stMetric"] {background:#211d30; border:1px solid #39324d; padding:16px; border-radius:14px;}
.movie-card {background:#211d30; border:1px solid #39324d; padding:14px 18px; border-radius:14px; margin:8px 0;}
.small-muted {color:#aaa3bb;font-size:0.88rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_data():
    return load_data()

@st.cache_resource
def get_models():
    matrix, *_ = get_data()
    user_model, item_model = load_cf_models(matrix)
    svd_model = train_or_load_svd(matrix)
    return user_model, item_model, svd_model

matrix,user_ids,item_ids,movies,train,val,test = get_data()
user_model,item_model,svd_model = get_models()
movie_by_id = movies.set_index("item_id")
id_to_idx = {int(item):i for i,item in enumerate(item_ids)}
idx_to_id = np.asarray(item_ids)
popularity = weighted_popularity(train,movies)

st.sidebar.markdown("# 🎬 CineMatch")
st.sidebar.caption("Personalized Movie Recommendation")
page = st.sidebar.radio("NAVIGATION",["Dashboard","Movie Recommendation",
    "Model Comparison","Cold Start","Movie Explorer","About"])
st.sidebar.markdown("---")
st.sidebar.caption("MovieLens 100K • Collaborative Filtering")

def movie_table(recs):
    if recs.empty:
        st.warning("Belum ada rekomendasi yang memenuhi syarat untuk pengguna ini.")
        return
    out=recs.copy()
    out["item_id"]=idx_to_id[out["item_idx"].astype(int)]
    out=out.merge(movies[["item_id","title","genres"]],on="item_id",how="left")
    out=out.rename(columns={"prediksi":"Predicted rating","title":"Movie","genres":"Genres"})
    cols=["Movie","Genres","Predicted rating"]
    if "jumlah_tetangga" in out: cols += ["jumlah_tetangga"]
    if "jumlah_rating" in out: cols += ["jumlah_rating"]
    st.dataframe(out[cols].round(3),use_container_width=True,hide_index=True)

if page=="Dashboard":
    st.title("🎬 CineMatch")
    st.subheader("Discover movies that match your taste.")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Users",f"{len(user_ids):,}")
    c2.metric("Movies",f"{len(item_ids):,}")
    c3.metric("Ratings",f"{len(train)+len(val)+len(test):,}")
    c4.metric("Matrix sparsity","93.7%")
    left,right=st.columns([1.1,1])
    with left:
        st.markdown("### Rating Distribution")
        fig=px.histogram(train,x="rating",color="rating",title="Training ratings",
                         template="plotly_dark",color_discrete_sequence=px.colors.sequential.Purples)
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("### Dataset Overview")
        st.write("MovieLens 100K")
        st.write(f"- Training: **{len(train):,}**")
        st.write(f"- Validation: **{len(val):,}**")
        st.write(f"- Testing: **{len(test):,}**")
        st.write("- Split: chronological per user")
        st.write("- Relevance threshold: rating ≥ 4")
    st.markdown("### Popular movies")
    st.dataframe(popularity.head(10)[["title","genres","count","mean","score"]]
                 .rename(columns={"title":"Movie","genres":"Genres","count":"Ratings",
                                  "mean":"Average rating","score":"Weighted score"})
                 .round(3),use_container_width=True,hide_index=True)

elif page=="Movie Recommendation":
    st.title("Personalized Movie Recommendation")
    st.write("Pilih pengguna dan algoritma untuk melihat film yang belum pernah diberi rating.")
    c1,c2,c3=st.columns([1,1.3,1])
    with c1: user_id=st.selectbox("User ID",options=list(map(int,user_ids)),index=0)
    with c2: algorithm=st.selectbox("Algorithm",["User-Based CF","Item-Based CF","Matrix Factorization (SVD)"])
    with c3: k=st.selectbox("Top-K",[5,10,20],index=1)
    u=int(np.where(user_ids==user_id)[0][0])
    if algorithm=="User-Based CF":
        rec=user_model.recommend(u,n=k,min_neighbors=5)
    elif algorithm=="Item-Based CF":
        rec=item_model.recommend(u,n=k,min_neighbors=5)
    else:
        raw=svd_predict(svd_model,u)
        seen=np.isfinite(matrix[u])
        candidates=np.flatnonzero(~seen & (svd_model["item_count"]>=5))
        selected=candidates[np.argsort(-raw[candidates],kind="stable")[:k]]
        rec=pd.DataFrame({"item_idx":selected,"prediksi":raw[selected],
                          "jumlah_rating":svd_model["item_count"][selected]})
    st.caption(f"Rekomendasi untuk User ID {user_id} menggunakan {algorithm}.")
    movie_table(rec)
    st.info("Predicted rating adalah estimasi model, bukan rating aktual atau jaminan pengguna akan menyukai film.")

elif page=="Model Comparison":
    st.title("Model Evaluation & Comparison")
    path=os.path.join(BASE,"results","model_comparison.csv")
    if os.path.exists(path):
        scores=pd.read_csv(path)
        st.caption("Evaluasi offline pada test set yang tidak digunakan untuk training atau tuning.")
        st.dataframe(scores.round(4),use_container_width=True,hide_index=True)
        metric=st.selectbox("Visualize metric",["RMSE","Precision@10","Recall@10"])
        fig=px.bar(scores,x="Model",y=metric,color="Model",title=f"Model comparison — {metric}",
                   template="plotly_dark",text_auto=".4f")
        st.plotly_chart(fig,use_container_width=True)
        st.markdown("**Interpretasi:** RMSE lebih rendah lebih baik; Precision@10 dan Recall@10 lebih tinggi lebih baik.")
    else:
        st.warning("File evaluasi belum tersedia. Jalankan `python -m src.train_and_evaluate` dari folder CineMatch.")

elif page=="Cold Start":
    st.title("Cold Start Recommendation")
    st.write("Pengguna baru dapat memilih beberapa film yang disukai. Sistem Item-Based menggunakan kemiripan item; jika dukungan data kurang, sistem memakai weighted popularity.")
    choices=st.multiselect("Pilih film yang disukai (minimal 1)",options=movies.item_id.tolist(),
                           format_func=lambda x: str(movies.loc[movies.item_id==x,"title"].iloc[0]))
    ratings={}
    if choices:
        cols=st.columns(min(3,len(choices)))
        for i,item_id in enumerate(choices):
            with cols[i%len(cols)]:
                title=movies.loc[movies.item_id==item_id,"title"].iloc[0]
                ratings[id_to_idx[int(item_id)]]=st.slider(f"Rating: {title}",1,5,5,key=f"cold_{item_id}")
    k=st.selectbox("Jumlah rekomendasi", [5,10,20],key="cold_k")
    if st.button("Generate recommendations",type="primary"):
        if not ratings:
            st.warning("Pilih minimal satu film terlebih dahulu.")
        else:
            rec=item_model.recommend_new_user(ratings,n=k,min_neighbors=1)
            if rec.empty:
                st.info("Belum cukup kemiripan. Menampilkan fallback popularitas.")
                st.dataframe(popularity.head(k)[["title","genres","score","count"]]
                             .rename(columns={"title":"Movie","genres":"Genres","score":"Weighted score","count":"Ratings"}),
                             use_container_width=True,hide_index=True)
            else:
                st.markdown("### Recommended for your taste")
                movie_table(rec)
    st.markdown("### Popularity fallback")
    st.dataframe(popularity.head(5)[["title","genres","score","count"]]
                 .rename(columns={"title":"Movie","genres":"Genres","score":"Weighted score","count":"Ratings"}),
                 use_container_width=True,hide_index=True)

elif page=="Movie Explorer":
    st.title("Movie Explorer")
    query=st.text_input("Search movie title")
    genre_list=sorted({g for s in movies.genres.fillna("") for g in str(s).split("|") if g})
    genre=st.selectbox("Filter genre",["All"]+genre_list)
    found=movies[movies.title.str.contains(query,case=False,na=False)] if query else movies.copy()
    if genre!="All": found=found[found.genres.fillna("").str.contains(genre,regex=False)]
    st.caption(f"{len(found):,} movies found")
    st.dataframe(found[["item_id","title","genres","release_date"]].head(200),
                 use_container_width=True,hide_index=True)

elif page=="About":
    st.title("About CineMatch")
    st.write("CineMatch adalah sistem rekomendasi film berbasis collaborative filtering menggunakan MovieLens 100K.")
    st.markdown("""
    **Algoritma**
    - **User-Based CF:** merekomendasikan film dari pola rating pengguna yang mirip.
    - **Item-Based CF:** merekomendasikan film yang mirip dengan film yang pernah disukai.
    - **Matrix Factorization (SVD):** mempelajari representasi laten pengguna dan film.

    **Evaluasi**
    - RMSE untuk akurasi prediksi rating.
    - Precision@K dan Recall@K untuk kualitas rekomendasi Top-K.
    - Cold-start menggunakan preferensi awal dan weighted-popularity fallback.

    **Dataset:** MovieLens 100K — 943 users, 1,682 movies, 100,000 ratings.
    """)
    st.caption("Academic Machine Learning Project • CineMatch")
