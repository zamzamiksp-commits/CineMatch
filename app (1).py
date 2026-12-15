import streamlit as st
import pandas as pd

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS: FLOATING GLASSMORPHISM
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

/* ---------- Background aplikasi (supaya efek kaca terlihat) ---------- */
.stApp {
    background:
        radial-gradient(circle at 12% 18%, rgba(229, 9, 20, 0.38), transparent 40%),
        radial-gradient(circle at 88% 78%, rgba(99, 102, 241, 0.38), transparent 45%),
        radial-gradient(circle at 50% 50%, rgba(16, 185, 129, 0.12), transparent 50%),
        #0b0b12;
    background-attachment: fixed;
}

/* Header bawaan transparan */
[data-testid="stHeader"] { background: transparent; }

/* ---------- SIDEBAR: wrapper transparan agar terlihat melayang ---------- */
section[data-testid="stSidebar"] {
    background: transparent !important;
    border: none !important;
    padding: 14px 0 14px 14px;
}

/* ---------- SIDEBAR: panel kaca ---------- */
section[data-testid="stSidebar"] > div:first-child {
    background: rgba(255, 255, 255, 0.07);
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

[data-testid="stSidebarHeader"] { background: transparent; }

/* Scrollbar tipis */
section[data-testid="stSidebar"] ::-webkit-scrollbar { width: 6px; }
section[data-testid="stSidebar"] ::-webkit-scrollbar-thumb {
    background: rgba(255, 255, 255, 0.25);
    border-radius: 10px;
}

/* Teks sidebar */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span { color: #f3f3f8 !important; }

/* Input / select bergaya kaca */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] div[data-baseweb="input"] > div,
section[data-testid="stSidebar"] div[data-baseweb="base-input"] {
    background: rgba(255, 255, 255, 0.10) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 14px !important;
}
section[data-testid="stSidebar"] input { color: #fff !important; }

/* Tombol sidebar */
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 14px;
    color: #fff;
    backdrop-filter: blur(8px);
    transition: all 0.25s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(229, 9, 20, 0.6);
    border-color: rgba(255, 255, 255, 0.45);
    transform: translateY(-2px);
}

/* ---------- Konten utama ---------- */
.hero-title {
    font-size: 2.6rem; font-weight: 700; margin-bottom: 0;
    background: linear-gradient(90deg, #ff4d5a, #a78bfa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { color: rgba(255,255,255,0.65); margin-bottom: 1.5rem; }

/* Kartu film kaca */
.movie-card {
    background: rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 20px;
    padding: 18px;
    margin-bottom: 16px;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.3);
    transition: transform 0.25s ease, border-color 0.25s ease;
}
.movie-card:hover {
    transform: translateY(-4px);
    border-color: rgba(255, 255, 255, 0.35);
}
.movie-title { font-size: 1.1rem; font-weight: 600; color: #fff; margin: 0; }
.movie-meta { font-size: 0.8rem; color: rgba(255,255,255,0.6); margin: 4px 0 10px; }
.movie-desc { font-size: 0.85rem; color: rgba(255,255,255,0.8); }
.badge {
    display: inline-block; padding: 3px 10px; margin: 0 6px 6px 0;
    font-size: 0.7rem; border-radius: 999px;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2);
    color: #fff;
}
.rating {
    float: right; font-weight: 600; color: #fbbf24;
    background: rgba(251,191,36,0.12);
    border: 1px solid rgba(251,191,36,0.3);
    padding: 2px 10px; border-radius: 999px; font-size: 0.8rem;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATA (GANTI dengan dataset/model rekomendasi milikmu)
# ============================================================
@st.cache_data
def load_movies() -> pd.DataFrame:
    data = [
        ("Inception", 2010, 8.8, "Action,Sci-Fi,Thriller", "Pencuri mimpi menanamkan ide ke pikiran target."),
        ("The Dark Knight", 2008, 9.0, "Action,Crime,Drama", "Batman melawan Joker yang mengacaukan Gotham."),
        ("Interstellar", 2014, 8.7, "Adventure,Drama,Sci-Fi", "Astronot mencari planet baru demi menyelamatkan umat manusia."),
        ("Parasite", 2019, 8.5, "Drama,Thriller", "Keluarga miskin menyusup ke kehidupan keluarga kaya."),
        ("Spirited Away", 2001, 8.6, "Animation,Fantasy,Adventure", "Gadis kecil terjebak di dunia roh."),
        ("The Godfather", 1972, 9.2, "Crime,Drama", "Saga keluarga mafia Corleone."),
        ("Your Name", 2016, 8.4, "Animation,Romance,Fantasy", "Dua remaja bertukar tubuh secara misterius."),
        ("Mad Max: Fury Road", 2015, 8.1, "Action,Adventure,Sci-Fi", "Pengejaran brutal di gurun pasca-apokaliptik."),
        ("Whiplash", 2014, 8.5, "Drama,Music", "Drummer muda ditempa oleh guru yang kejam."),
        ("La La Land", 2016, 8.0, "Romance,Music,Drama", "Kisah cinta musisi jazz dan aktris di Los Angeles."),
        ("Get Out", 2017, 7.8, "Horror,Thriller", "Kunjungan ke rumah pacar berubah mengerikan."),
        ("Coco", 2017, 8.4, "Animation,Family,Music", "Anak laki-laki menjelajah Land of the Dead."),
        ("Joker", 2019, 8.4, "Crime,Drama,Thriller", "Asal-usul badut yang jatuh ke dalam kegilaan."),
        ("Avengers: Endgame", 2019, 8.4, "Action,Adventure,Sci-Fi", "Para pahlawan berusaha membalikkan kehancuran Thanos."),
        ("The Conjuring", 2013, 7.5, "Horror,Thriller", "Penyelidik paranormal menghadapi entitas jahat."),
    ]
    df = pd.DataFrame(data, columns=["title", "year", "rating", "genres", "overview"])
    df["genre_list"] = df["genres"].str.split(",")
    return df


def recommend_similar(df: pd.DataFrame, title: str, n: int = 5) -> pd.DataFrame:
    """Rekomendasi sederhana berbasis kemiripan genre (Jaccard)."""
    base = set(df.loc[df["title"] == title, "genre_list"].iloc[0])
    scores = []
    for _, row in df.iterrows():
        if row["title"] == title:
            continue
        g = set(row["genre_list"])
        scores.append((len(base & g) / len(base | g), row["rating"], row["title"]))
    scores.sort(reverse=True)
    top = [t for _, _, t in scores[:n]]
    return df[df["title"].isin(top)].set_index("title").loc[top].reset_index()


def render_card(row: pd.Series):
    badges = "".join(f'<span class="badge">{g}</span>' for g in row["genre_list"])
    st.markdown(f"""
    <div class="movie-card">
        <span class="rating">⭐ {row['rating']}</span>
        <p class="movie-title">{row['title']}</p>
        <p class="movie-meta">{row['year']}</p>
        {badges}
        <p class="movie-desc">{row['overview']}</p>
    </div>
    """, unsafe_allow_html=True)


movies = load_movies()
all_genres = sorted({g for lst in movies["genre_list"] for g in lst})

# ============================================================
# SIDEBAR (Floating Glass)
# ============================================================
with st.sidebar:
    st.markdown("## 🎬 CineMatch")
    st.caption("Temukan film favoritmu berikutnya")
    st.markdown("---")

    mode = st.radio("Mode", ["🔎 Jelajah Film", "✨ Rekomendasi Mirip"], label_visibility="collapsed")

    if mode == "🔎 Jelajah Film":
        search = st.text_input("Cari judul", placeholder="mis. Inception")
        genres = st.multiselect("Genre", all_genres)
        year_range = st.slider("Tahun rilis", int(movies.year.min()), int(movies.year.max()),
                               (int(movies.year.min()), int(movies.year.max())))
        min_rating = st.slider("Rating minimum", 0.0, 10.0, 7.0, 0.1)
        sort_by = st.selectbox("Urutkan", ["Rating tertinggi", "Terbaru", "Judul A-Z"])
    else:
        picked = st.selectbox("Pilih film yang kamu suka", movies["title"].tolist())
        n_rec = st.slider("Jumlah rekomendasi", 3, 8, 5)
        go = st.button("✨ Cari Rekomendasi")

    st.markdown("---")
    st.caption("Dibuat dengan ❤️ memakai Streamlit")

# ============================================================
# MAIN
# ============================================================
st.markdown('<h1 class="hero-title">CineMatch</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">Rekomendasi film yang cocok dengan seleramu.</p>', unsafe_allow_html=True)

if mode == "🔎 Jelajah Film":
    df = movies.copy()
    if search:
        df = df[df["title"].str.contains(search, case=False)]
    if genres:
        df = df[df["genre_list"].apply(lambda g: any(x in g for x in genres))]
    df = df[(df["year"].between(*year_range)) & (df["rating"] >= min_rating)]

    if sort_by == "Rating tertinggi":
        df = df.sort_values("rating", ascending=False)
    elif sort_by == "Terbaru":
        df = df.sort_values("year", ascending=False)
    else:
        df = df.sort_values("title")

    st.markdown(f"**{len(df)} film ditemukan**")
    if df.empty:
        st.info("Tidak ada film yang cocok. Coba ubah filter di sidebar.")
    else:
        cols = st.columns(3)
        for i, (_, row) in enumerate(df.iterrows()):
            with cols[i % 3]:
                render_card(row)
else:
    st.markdown(f"### Karena kamu suka **{picked}**")
    if go or True:
        recs = recommend_similar(movies, picked, n_rec)
        cols = st.columns(3)
        for i, (_, row) in enumerate(recs.iterrows()):
            with cols[i % 3]:
                render_card(row)
