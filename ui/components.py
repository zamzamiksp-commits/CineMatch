"""Komponen tampilan CineMatch: tema, kartu poster, dan skeleton."""
from html import escape
from pathlib import Path
from urllib.parse import quote_plus
import re
import zlib

import streamlit as st

CSS = (Path(__file__).with_name("theme.css")).read_text(encoding="utf-8")


def load_theme():
    st.markdown(f"<style>\n{CSS.replace(chr(10) * 2, chr(10))}</style>", unsafe_allow_html=True)


def trailer_url(title):
    return "https://www.youtube.com/results?search_query=" + quote_plus(f"{title} trailer")


def _card(film):
    """film: dict berisi title, genres, dan note (opsional)."""
    title = str(film["title"])
    year = re.search(r"\((\d{4})\)\s*$", title)
    name = escape(title[: year.start()].strip() if year else title)
    genres = str(film.get("genres") or "").replace("|", ", ")
    hue = zlib.crc32(genres.split(",")[0].encode()) % 360   # warna tetap per genre
    return (
        f'<div class="cm-card" tabindex="0"><div class="cm-poster" style="--hue:{hue}"><b>{name}</b></div>'
        f'<div class="cm-info"><strong>{name}</strong><em>{escape(str(film.get("note", "")))}</em>'
        f'<span>{year.group(1) if year else ""} {escape(genres)}</span>'
        f'<a href="{trailer_url(title)}" target="_blank" rel="noopener">Cari trailer</a></div></div>'
    )


def cards(films, layout="row"):
    """layout: 'row' (geser horizontal) atau 'grid'."""
    html = "".join(_card(f) for f in films)
    st.markdown(f'<div class="cm-{layout}">{html}</div>', unsafe_allow_html=True)


def skeleton(count=8, layout="row"):
    """Memakai class .cm-card yang sama sehingga tidak terjadi layout shift."""
    html = '<div class="cm-card cm-skel"></div>' * count
    st.markdown(f'<div class="cm-{layout}" aria-busy="true">{html}</div>', unsafe_allow_html=True)
