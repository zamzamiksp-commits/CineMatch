"""Komponen tampilan CineMatch: tema, kartu poster, dan skeleton."""
from html import escape
from pathlib import Path
from urllib.parse import quote_plus
import re
import zlib

import streamlit as st

from ui.posters import api_key, poster_urls

CSS = (Path(__file__).with_name("theme.css")).read_text(encoding="utf-8")


FOLLOW_CURSOR = """
<script>
if (!window.cmCursor) {
  window.cmCursor = true;
  document.addEventListener("pointermove", (e) => {
    const root = document.documentElement.style;
    root.setProperty("--mx", e.clientX + "px");
    root.setProperty("--my", e.clientY + "px");
    const hue = Math.round(e.clientX / window.innerWidth * 300 + e.clientY / window.innerHeight * 60);
    root.setProperty("--hue", hue);
  }, {passive: true});
}
if (!window.cmPage) {
  window.cmPage = true;
  const getMain = () => document.querySelector('[data-testid="stMainBlockContainer"]');
  let settle, fallback, observer;
  const enter = () => {
    const m = getMain();
    if (observer) observer.disconnect();
    clearTimeout(settle); clearTimeout(fallback);
    if (!m) return;
    m.classList.remove("cm-leave");
    m.classList.add("cm-enter");
    setTimeout(() => m.classList.remove("cm-enter"), 600);
  };
  document.addEventListener("click", (e) => {
    const item = e.target.closest('section[data-testid="stSidebar"] label[data-baseweb="radio"]');
    const m = getMain();
    if (!item || !m) return;
    m.classList.remove("cm-enter");
    m.classList.add("cm-leave");
    if (observer) observer.disconnect();
    observer = new MutationObserver(() => {
      clearTimeout(settle);
      settle = setTimeout(enter, 150);
    });
    observer.observe(m, {childList: true, subtree: true});
    settle = setTimeout(enter, 450);
    clearTimeout(fallback);
    fallback = setTimeout(enter, 3000);
  }, true);
}
</script>
"""


def load_theme():
    st.markdown(f"<style>\n{CSS.replace(chr(10) * 2, chr(10))}</style>", unsafe_allow_html=True)
    st.html(FOLLOW_CURSOR, unsafe_allow_javascript=True)


def trailer_url(title):
    return "https://www.youtube.com/results?search_query=" + quote_plus(f"{title} trailer")


def _card(film, poster=""):
    """film: dict berisi title, genres, dan note (opsional)."""
    title = str(film["title"])
    year = re.search(r"\((\d{4})\)\s*$", title)
    name = escape(title[: year.start()].strip() if year else title)
    genres = str(film.get("genres") or "").replace("|", ", ")
    hue = zlib.crc32(genres.split(",")[0].encode()) % 360   # warna tetap per genre
    # judul tetap ada di bawah gambar, terlihat bila poster gagal dimuat
    image = f'<img src="{escape(poster)}" alt="Poster {name}" loading="lazy">' if poster else ""
    return (
        f'<div class="cm-card" tabindex="0"><div class="cm-poster" style="--hue:{hue}"><b>{name}</b>{image}</div>'
        f'<div class="cm-info"><strong>{name}</strong><em>{escape(str(film.get("note", "")))}</em>'
        f'<span>{year.group(1) if year else ""} {escape(genres)}</span>'
        f'<a href="{trailer_url(title)}" target="_blank" rel="noopener">Cari trailer</a></div></div>'
    )


def cards(films, layout="row"):
    """layout: 'row' (geser horizontal) atau 'grid'."""
    area = st.empty()
    if api_key():
        with area.container():
            skeleton(min(len(films), 12), layout)        # tampil selama poster diambil
    posters = poster_urls([str(f["title"]) for f in films])
    html = "".join(_card(f, posters.get(str(f["title"]), "")) for f in films)
    with area.container():
        st.markdown(f'<div class="cm-{layout}">{html}</div>', unsafe_allow_html=True)
        if api_key():
            st.caption("Poster dari TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB.")


def skeleton(count=8, layout="row"):
    """Memakai class .cm-card yang sama sehingga tidak terjadi layout shift."""
    html = '<div class="cm-card cm-skel"></div>' * count
    st.markdown(f'<div class="cm-{layout}" aria-busy="true">{html}</div>', unsafe_allow_html=True)
