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
    weighted_popularity
)
from ui.components import load_theme, cards, skeleton, trailer_url

st.set_page_config(page_title="CineMatch | Movie Recommender", page_icon="🎬",
                   layout="wide", initial_sidebar_state="auto")

load_theme()


# ============================================================
# FLOATING GLASSMORPHISM SIDEBAR
# Dipanggil SETELAH load_theme() agar menimpa gaya sidebar lama.
# Ubah GLASS_BACKGROUND = False jika tidak ingin background app diganti.
# ============================================================
GLASS_BACKGROUND = True

def load_glass_sidebar():
    css = """
    <style>
    /* ---------- Sidebar: wrapper transparan -> kesan melayang ---------- */
    section[data-testid="stSidebar"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 14px 0 14px 14px;
    }

    /* ---------- Sidebar: panel kaca ---------- */
    section[data-testid="stSidebar"] > div:first-child {
        background: rgba(255, 255, 255, 0.07) !important;
        backdrop-filter: blur(20px) saturate(170%);
        -webkit-backdrop-filter: blur(20px) saturate(170%);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 26px;
        box-shadow:
            0 10px 40px rgba(0, 0, 0, 0.45),
            inset 0 1px 0 rgba(255, 255, 255, 0.28);
        height: calc(100vh - 28px);
        overflow-y: auto;
    }
    [data-testid="stSidebarHeader"] { background: transparent !important; }
    [data-testid="stSidebarContent"] { background: transparent !important; }

    /* Scrollbar tipis */
    section[data-testid="stSidebar"] ::-webkit-scrollbar { width: 6px; }
    section[data-testid="stSidebar"] ::-webkit-scrollbar-thumb {
        background: rgba(255, 255, 255, 0.25);
        border-radius: 10px;
    }

    /* Teks */
    section[data-testid="stSidebar"] h1 { color: #fff !important; font-weight: 700; }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #f3f3f8 !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.15) !important;
    }

    /* ---------- Menu navigasi (radio) jadi pill kaca ---------- */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 6px;
    }
    section[data-testid="stSidebar"] label[data-baseweb="radio"] {
        width: 100%;
        padding: 10px 14px;
        margin: 0;
        border-radius: 14px;
        border: 1px solid transparent;
        background: transparent;
        transition: all 0.25s ease;
        cursor: pointer;
    }
    /* sembunyikan bulatan radio */
    section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {
        display: none;
    }
    section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {
        background: rgba(255, 255, 255, 0.10);
        border-color: rgba(255, 255, 255, 0.18);
        transform: translateX(3px);
    }
    /* item aktif */
    section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {
        background: linear-gradient(135deg, rgba(229, 9, 20, 0.55), rgba(229, 9, 20, 0.25));
        border-color: rgba(255, 255, 255, 0.30);
        box-shadow: 0 4px 18px rgba(229, 9, 20, 0.35);
    }
    section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p {
        font-weight: 600;
    }

    /* ---------- Widget lain di sidebar (kalau ditambah nanti) ---------- */
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
    section[data-testid="stSidebar"] div[data-baseweb="input"] > div {
        background: rgba(255, 255, 255, 0.10) !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
        border-radius: 14px !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 14px;
        color: #fff;
        transition: all 0.25s ease;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(229, 9, 20, 0.6);
        transform: translateY(-2px);
    }

    /* Layar kecil: jarak lebih rapat */
    @media (max-width: 768px) {
        section[data-testid="stSidebar"] { padding: 8px 0 8px 8px; }
        section[data-testid="stSidebar"] > div:first-child {
            height: calc(100vh - 16px);
            border-radius: 20px;
        }
    }
    """
    if GLASS_BACKGROUND:
        # Glassmorphism butuh latar berwarna supaya efek blur terlihat
        css += """
    .stApp {
  background:
    radial-gradient(520px circle at var(--mx) var(--my), hsl(var(--hue) 90% 50% / 0.45), transparent 70%),
    radial-gradient(circle at 12% 18%, hsl(var(--hue) 90% 45% / 0.25), transparent 40%),
    radial-gradient(circle at 88% 78%, rgba(99, 102, 241, 0.32), transparent 45%),
    #0b0b12 !important;
  background-attachment: fixed !important;
}
    [data-testid="stHeader"] { background: transparent !important; }
    """
    css += "</style>"
    st.markdown(css, unsafe_allow_html=True)


load_glass_sidebar()


@st.cache_data
def get_data():
    return load_data()

@st.cache_resource
def get_models():
    matrix, *_ = get_data()
    user_model, item_model = load_cf_models(matrix)
    svd_model = train_or_load_svd(matrix)
    return user_model, item_model, svd_model

boot = st.empty()
with boot.container():
    skeleton(8)
matrix,user_ids,item_ids,movies,train,val,test = get_data()
user_model,item_model,svd_model = get_models()
boot.empty()
movie_by_id = movies.set_index("item_id")
id_to_idx = {int(item):i for i,item in enumerate(item_ids)}
idx_to_id = np.asarray(item_ids)
popularity = weighted_popularity(train,movies)

st.sidebar.markdown("# 🎬 CineMatch")
st.sidebar.caption("Personalized Movie Recommendation")
page = st.sidebar.radio("NAVIGATION",["Dashboard","Movie Recommendation",
 "Model Comparison","Cold Start","Movie Explorer","Mood Picker","Daftar Saya","About"])
st.sidebar.markdown("# 🎬 CineMatch")
st.sidebar.caption("Personalized Movie Recommendation")
page = st.sidebar.radio("NAVIGATION",["Dashboard","Movie Recommendation",
 "Model Comparison","Cold Start","Movie Explorer","Mood Picker","Daftar Saya","About"])

# ===== Transisi halaman: animasi diputar ulang tiap pindah menu =====
if st.session_state.get("_last_page") != page:
    st.session_state["_last_page"] = page
    st.session_state["_anim_flip"] = not st.session_state.get("_anim_flip", False)
_anim = "cm-in-a" if st.session_state.get("_anim_flip") else "cm-in-b"
_PAGE_ANIM_CSS = """
<style>
@keyframes cm-in-a { from { opacity: 0; transform: translateY(22px); filter: blur(6px); } to { opacity: 1; transform: none; filter: blur(0); } }
@keyframes cm-in-b { from { opacity: 0; transform: translateY(22px); filter: blur(6px); } to { opacity: 1; transform: none; filter: blur(0); } }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > * {
    animation: ANIM .7s cubic-bezier(.22, 1, .36, 1) backwards;
}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:nth-child(2) { animation-delay: .06s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:nth-child(3) { animation-delay: .12s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:nth-child(4) { animation-delay: .18s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:nth-child(5) { animation-delay: .24s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:nth-child(n+6) { animation-delay: .3s; }
@media (prefers-reduced-motion: reduce) {
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > * { animation: none; }
}
</style>
"""
st.markdown(_PAGE_ANIM_CSS.replace("ANIM", _anim), unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.caption("MovieLens 100K • Collaborative Filtering")
st.sidebar.markdown("---")
st.sidebar.caption("MovieLens 100K • Collaborative Filtering")

st.session_state.setdefault("my_list", [])   # item_id, berlaku selama sesi

def films_from(recs):
    """Mengubah tabel rekomendasi model menjadi data kartu."""
    films=[]
    for r in recs.itertuples():
        m=movie_by_id.loc[int(idx_to_id[int(r.item_idx)])]
        films.append({"title":m.title,"genres":m.genres,"note":f"Prediksi {r.prediksi:.1f} / 5"})
    return films

def popular_films(n):
    return [{"title":r.title,"genres":r.genres,"note":f"Rata-rata {r.mean:.1f} / 5"}
            for r in popularity.head(n).itertuples()]

def reasons(algorithm,u,item):
    """Alasan rekomendasi sesuai algoritma."""
    title=lambda i: movie_by_id.loc[int(idx_to_id[int(i)]),"title"]
    if algorithm=="User-Based CF":
        a=user_model.explain(u,item)
        if a.empty: return "Belum ada pengguna serupa untuk film ini."
        return f"{len(a)} pengguna berselera mirip memberi rata-rata {a.rating.mean():.1f} / 5."
    if algorithm=="Item-Based CF":
        a=item_model.explain(u,item,top=3)
        return "Mirip dengan yang pernah Anda nilai: "+", ".join(f"{title(r.item_idx)} ({r.rating:.0f}/5)" for r in a.itertuples())
    rated=np.flatnonzero(np.isfinite(matrix[u])); q=svd_model["item_factors"]
    sim=q[rated]@q[item]/(np.linalg.norm(q[rated],axis=1)*np.linalg.norm(q[item])+1e-9)
    return "Terdekat di ruang faktor laten: "+", ".join(title(i) for i in rated[np.argsort(-sim)[:3]])

def add_to_list(item_id):
    st.session_state.my_list.append(item_id)

if page=="Dashboard":
    st.title("CineMatch")
    st.subheader("Temukan film yang cocok dengan selera Anda.")
    st.markdown("### Sedang populer")
    cards(popular_films(12))
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Users",f"{len(user_ids):,}")
    c2.metric("Movies",f"{len(item_ids):,}")
    c3.metric("Ratings",f"{len(train)+len(val)+len(test):,}")
    c4.metric("Matrix sparsity","93.7%")
    left,right=st.columns([1.1,1])
    with left:
        st.markdown("### Rating Distribution")
        fig=px.histogram(train,x="rating",color="rating",title="Training ratings",
                         template="plotly_dark",color_discrete_sequence=["#e50914"]*5)
        st.plotly_chart(fig,width="stretch")
    with right:
        st.markdown("### Dataset Overview")
        st.write("MovieLens 100K")
        st.write(f"- Training: **{len(train):,}**")
        st.write(f"- Validation: **{len(val):,}**")
        st.write(f"- Testing: **{len(test):,}**")
        st.write("- Split: chronological per user")
        st.write("- Relevance threshold: rating ≥ 4")
elif page=="Movie Recommendation":
    st.title("Personalized Movie Recommendation")
    st.write("Pilih pengguna dan algoritma untuk melihat film yang belum pernah diberi rating.")
    c1,c2,c3=st.columns([1,1.3,1])
    with c1: user_id=st.selectbox("User ID",options=list(map(int,user_ids)),index=0)
    with c2: algorithm=st.selectbox("Algorithm",["User-Based CF","Item-Based CF","Matrix Factorization (SVD)"])
    with c3: k=st.selectbox("Top-K",[5,10,20],index=1)
    u=int(np.where(user_ids==user_id)[0][0])
    slot=st.empty()
    clicked=slot.button("Cari Jodoh Film",icon=":material/arrow_forward:",type="primary",key="cm_match")
    area=st.empty()
    choice=(user_id,algorithm,k)
    if clicked:
        slot.button("Mencari film…",disabled=True,key="cm_loading")
        with area.container():
            skeleton(k,"grid")
        if algorithm=="User-Based CF":
            rec=user_model.recommend(u,n=k,min_neighbors=5)
        elif algorithm=="Item-Based CF":
            rec=item_model.recommend(u,n=k,min_neighbors=5)
        else:
            raw=svd_predict(svd_model,u)
            candidates=np.flatnonzero(~np.isfinite(matrix[u]) & (svd_model["item_count"]>=5))
            selected=candidates[np.argsort(-raw[candidates],kind="stable")[:k]]
            rec=pd.DataFrame({"item_idx":selected,"prediksi":raw[selected]})
        st.session_state.result=(choice,rec)
        slot.button("Cari Jodoh Film",icon=":material/arrow_forward:",type="primary",key="cm_match_again")
    saved=st.session_state.get("result")
    if saved and saved[0]==choice:
        rec=saved[1]
        if rec.empty:
            area.warning("Belum ada rekomendasi untuk pengguna ini. Coba algoritma lain.")
        else:
            with area.container():
                cards(films_from(rec),"grid")
            st.markdown("### Detail film")
            item=st.selectbox("Pilih film",rec.item_idx.astype(int).tolist(),
                              format_func=lambda i: movie_by_id.loc[int(idx_to_id[i]),"title"])
            item_id=int(idx_to_id[item]); film=movie_by_id.loc[item_id]
            score=float(rec.loc[rec.item_idx==item,"prediksi"].iloc[0])
            st.write(f"**Genre:** {str(film.genres).replace('|', ', ')}. **Prediksi rating:** {score:.2f} / 5")
            st.write(reasons(algorithm,u,item))
            a,b=st.columns(2)
            a.link_button("Cari trailer",trailer_url(film.title),icon=":material/play_arrow:",width="stretch")
            added=item_id in st.session_state.my_list
            b.button("Sudah di Daftar Saya" if added else "Daftar Saya",icon=":material/check:" if added else ":material/add:",
                     disabled=added,on_click=add_to_list,args=(item_id,),width="stretch")

elif page=="Model Comparison":
    st.title("Model Evaluation & Comparison")
    path=os.path.join(BASE,"results","model_comparison.csv")
    if os.path.exists(path):
        scores=pd.read_csv(path)
        st.caption("Evaluasi offline pada test set yang tidak digunakan untuk training atau tuning.")
        st.dataframe(scores.round(4),width="stretch",hide_index=True)
        metric=st.selectbox("Visualize metric",["RMSE","Precision@10","Recall@10"])
        fig=px.bar(scores,x="Model",y=metric,color="Model",title=f"Model comparison — {metric}",
                   template="plotly_dark",text_auto=".4f")
        st.plotly_chart(fig,width="stretch")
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
                st.info("Belum cukup kemiripan. Menampilkan film populer.")
                cards(popular_films(k),"grid")
            else:
                st.markdown("### Sesuai selera Anda")
                cards(films_from(rec),"grid")
    st.markdown("### Film populer")
    cards(popular_films(10))

elif page=="Movie Explorer":
    st.title("Movie Explorer")
    query=st.text_input("Search movie title")
    genre_list=sorted({g for s in movies.genres.fillna("") for g in str(s).split("|") if g})
    genre=st.selectbox("Filter genre",["All"]+genre_list)
    found=movies[movies.title.str.contains(query,case=False,na=False)] if query else movies.copy()
    if genre!="All": found=found[found.genres.fillna("").str.contains(genre,regex=False)]
    st.caption(f"{len(found):,} movies found")
    cards(found.head(48)[["title","genres"]].to_dict("records"),"grid")
    if len(found)>48: st.caption("Menampilkan 48 film pertama. Persempit pencarian untuk melihat yang lain.")

elif page=="Daftar Saya":
    st.title("Daftar Saya")
    if st.session_state.my_list:
        cards(movie_by_id.loc[st.session_state.my_list][["title","genres"]].to_dict("records"),"grid")
        st.button("Kosongkan daftar",icon=":material/delete:",on_click=st.session_state.my_list.clear)
    else:
        st.info("Daftar masih kosong. Tambahkan film dari halaman Movie Recommendation.")

elif page=="Mood Picker":
    st.title("Mood Picker")
    st.write("Lagi mood apa hari ini? Pilih satu, CineMatch carikan filmnya.")
    MOODS = {
        "Ingin ketawa": ["Comedy"],
        "Ingin tegang": ["Thriller", "Horror"],
        "Lagi romantis": ["Romance"],
        "Ingin petualangan": ["Adventure", "Sci-Fi", "Fantasy"],
        "Ingin berpikir": ["Mystery", "Crime", "Drama"],
        "Santai dan hangat": ["Musical", "Animation", "Children's"],
    }
    MOOD_CSS = """
<style>
.st-key-mood_pick div[role="radiogroup"] { gap: 10px; flex-wrap: wrap; }
.st-key-mood_pick label[data-baseweb="radio"] {
    padding: 10px 20px; margin: 0; border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.25);
    background: rgba(255,255,255,0.06);
    transition: all .2s ease; cursor: pointer;
}
.st-key-mood_pick label[data-baseweb="radio"] > div:first-child { display: none; }
.st-key-mood_pick label[data-baseweb="radio"] p {
    font-family: Archivo, Arial, sans-serif; font-stretch: 85%;
    font-weight: 700; font-size: .85rem;
    letter-spacing: .08em; text-transform: uppercase; color: #fff;
}
.st-key-mood_pick label[data-baseweb="radio"]:hover {
    background: rgba(255,255,255,0.14); border-color: #fff; transform: translateY(-2px);
}
.st-key-mood_pick label[data-baseweb="radio"]:has(input:checked) {
    background: #e50914; border-color: #e50914; box-shadow: 0 6px 20px rgba(229,9,20,.45);
}
</style>
"""
    st.markdown(MOOD_CSS, unsafe_allow_html=True)
    mood = st.radio("Mood", list(MOODS), horizontal=True,
                    label_visibility="collapsed", key="mood_pick")
    wanted = MOODS[mood]
    pool = popularity[popularity.genres.fillna("").apply(
        lambda g: any(x in g.split("|") for x in wanted))]

    def to_card(r):
        return {"title": r.title, "genres": r.genres, "note": f"Rata-rata {r.mean:.1f} / 5"}

    if pool.empty:
        st.info("Belum ada film untuk mood ini.")
    else:
        st.markdown("### Cocok untuk mood ini")
        cards([to_card(r) for r in pool.head(12).itertuples()])
        st.markdown("### Masih bingung?")
        if st.button("Kejutkan aku", icon=":material/casino:", type="primary"):
            pick = pool.head(50).sample(1)
            st.balloons()
            cards([to_card(r) for r in pick.itertuples()])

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
    st.caption("Poster: TMDB (themoviedb.org). This product uses the TMDB API but is not endorsed or certified by TMDB.")
    st.caption("Academic Machine Learning Project • CineMatch")
