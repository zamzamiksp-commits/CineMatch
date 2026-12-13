"""Poster asli dari TMDB. Tanpa API key, kartu kembali memakai poster warna."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import streamlit as st


def api_key():
    try:
        return str(st.secrets.get("TMDB_API_KEY", "")).strip()
    except FileNotFoundError:
        return ""


def clean_title(title):
    """'Shawshank Redemption, The (1994)' -> ('The Shawshank Redemption', '1994')."""
    year = re.search(r"\((\d{4})\)\s*$", title)
    name = title[: year.start()].strip() if year else title.strip()
    name = re.sub(r"\s*\(.*\)\s*$", "", name)            # buang judul alternatif
    article = re.match(r"(.*), (The|A|An|Les|Le|La|Il|El|Das|Der|Die)$", name)
    if article:
        name = f"{article[2]} {article[1]}"
    return name, year[1] if year else ""


def _search(title, key):
    """URL poster, atau '' bila TMDB tidak menemukannya."""
    name, year = clean_title(title)
    for y in ([year, ""] if year else [""]):              # coba lagi tanpa tahun
        params = {"query": name, **({"year": y} if y else {})}
        headers = {}
        if key.startswith("eyJ"):                         # Read Access Token (v4)
            headers["Authorization"] = f"Bearer {key}"
        else:                                             # API Key (v3)
            params["api_key"] = key
        url = "https://api.themoviedb.org/3/search/movie?" + urlencode(params)
        with urlopen(Request(url, headers=headers), timeout=8) as response:
            for film in json.load(response)["results"]:
                if film.get("poster_path"):
                    return "https://image.tmdb.org/t/p/w342" + film["poster_path"]
    return ""


@st.cache_resource
def _cache():
    return {}


def poster_urls(titles):
    """Mengambil poster secara paralel. Kegagalan jaringan tidak disimpan di cache."""
    key, cache = api_key(), _cache()
    if not key:
        return {}

    def safe(title):
        try:
            return title, _search(title, key)
        except (OSError, ValueError, KeyError):
            return title, None

    missing = [t for t in dict.fromkeys(titles) if t not in cache]
    with ThreadPoolExecutor(max_workers=8) as pool:
        cache.update({t: url for t, url in pool.map(safe, missing) if url is not None})
    return {t: cache.get(t, "") for t in titles}
