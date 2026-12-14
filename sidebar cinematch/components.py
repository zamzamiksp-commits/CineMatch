"""Komponen tampilan CineMatch: tema, kartu poster, dan skeleton."""
from html import escape
from pathlib import Path
from urllib.parse import quote_plus
import re
import zlib

import streamlit as st

from ui.posters import api_key, poster_urls

CSS = (
    (Path(__file__).with_name("theme.css")).read_text(encoding="utf-8")
    + "\n"
    + (Path(__file__).with_name("sidebar.css")).read_text(encoding="utf-8")
)


FOLLOW_CURSOR = """<script>
if (!window.cmCursor) {
  window.cmCursor = true;
  document.addEventListener("pointermove", (e) => {
    const root = document.documentElement.style;
    root.setProperty("--mx", e.clientX + "px");
    root.setProperty("--my", e.clientY + "px");
  }, {passive: true});
}

if (!window.cmSidebarFX) {
  window.cmSidebarFX = true;

  const getSidebarParts = () => {
    const sb = document.querySelector('section[data-testid="stSidebar"]');
    if (!sb) return {};
    const content = sb.querySelector('div[data-testid="stSidebarContent"]') || sb.firstElementChild;
    const group = sb.querySelector('div[role="radiogroup"]');
    return { sb, content, group };
  };

  window.cmSyncSidebar = () => {
    const { group } = getSidebarParts();
    if (!group) return;

    const labels = Array.from(group.querySelectorAll('label[data-baseweb="radio"]'));
    let activeLabel = null;
    for (const label of labels) {
      const input = label.querySelector('input[type="radio"]');
      const isChecked = Boolean(input && input.checked);
      if (isChecked) {
        label.setAttribute("data-cm-active", "true");
        activeLabel = label;
      } else {
        label.removeAttribute("data-cm-active");
      }
    }

    if (!activeLabel) return;
    group.dataset.pillReady = "true";

    const y = activeLabel.offsetTop;
    const h = activeLabel.offsetHeight;
    if (!h) return;

    if (!group.dataset.pillMounted && window.__cmLastPill) {
      group.dataset.pillSnap = "true";
      group.style.setProperty("--pill-y", window.__cmLastPill.y + "px");
      group.style.setProperty("--pill-h", window.__cmLastPill.h + "px");
      group.style.setProperty("--pill-opacity", "1");
      void group.offsetHeight;
      delete group.dataset.pillSnap;
    }

    group.dataset.pillMounted = "true";
    requestAnimationFrame(() => {
      group.style.setProperty("--pill-y", y + "px");
      group.style.setProperty("--pill-h", h + "px");
      group.style.setProperty("--pill-opacity", "1");
      window.__cmLastPill = { y, h };
    });

    if (!group.__cmResizeObserved && typeof ResizeObserver !== "undefined") {
      group.__cmResizeObserved = true;
      new ResizeObserver(() => window.cmSyncSidebar()).observe(group);
    }
  };

  const reducedMotion = () =>
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let pointerRaf = 0;
  let lastPointer = null;
  document.addEventListener("pointermove", (e) => {
    lastPointer = { x: e.clientX, y: e.clientY };
    if (pointerRaf) return;
    pointerRaf = requestAnimationFrame(() => {
      pointerRaf = 0;
      const { sb, content } = getSidebarParts();
      if (!sb || !content || !lastPointer) return;

      const expanded = sb.getAttribute("aria-expanded") !== "false";
      const rect = content.getBoundingClientRect();
      const inside =
        expanded &&
        rect.width > 0 &&
        lastPointer.x >= rect.left &&
        lastPointer.x <= rect.right &&
        lastPointer.y >= rect.top &&
        lastPointer.y <= rect.bottom;

      if (!inside) {
        content.style.setProperty("--sb-spot-opacity", "0");
        content.style.setProperty("--sb-px", "0");
        content.style.setProperty("--sb-py", "0");
        return;
      }

      const localX = lastPointer.x - rect.left;
      const localY = lastPointer.y - rect.top;
      content.style.setProperty("--sb-mx", localX + "px");
      content.style.setProperty("--sb-my", localY + "px");
      content.style.setProperty("--sb-spot-opacity", "1");

      if (!reducedMotion()) {
        const px = Math.max(-1, Math.min(1, (localX / rect.width - 0.5) * 2));
        const py = Math.max(-1, Math.min(1, (localY / rect.height - 0.5) * 2));
        content.style.setProperty("--sb-px", px.toFixed(3));
        content.style.setProperty("--sb-py", py.toFixed(3));
      } else {
        content.style.setProperty("--sb-px", "0");
        content.style.setProperty("--sb-py", "0");
      }
    });
  }, { passive: true });

  document.addEventListener("pointerleave", () => {
    const { content } = getSidebarParts();
    if (!content) return;
    content.style.setProperty("--sb-spot-opacity", "0");
    content.style.setProperty("--sb-px", "0");
    content.style.setProperty("--sb-py", "0");
  });

  let scrollRaf = 0;
  document.addEventListener("scroll", (e) => {
    if (reducedMotion() || scrollRaf) return;
    const target = e.target === document ? document.scrollingElement : e.target;
    const top = target && typeof target.scrollTop === "number" ? target.scrollTop : window.scrollY || 0;
    scrollRaf = requestAnimationFrame(() => {
      scrollRaf = 0;
      const { content } = getSidebarParts();
      if (!content) return;
      const clamped = Math.max(-160, Math.min(160, top * 0.4));
      content.style.setProperty("--sb-scroll", clamped.toFixed(1) + "px");
    });
  }, { capture: true, passive: true });

  document.addEventListener("change", (e) => {
    if (e.target && e.target.closest && e.target.closest('section[data-testid="stSidebar"] div[role="radiogroup"]')) {
      window.cmSyncSidebar();
    }
  });

  let mutRaf = 0;
  new MutationObserver(() => {
    if (mutRaf) return;
    mutRaf = requestAnimationFrame(() => {
      mutRaf = 0;
      window.cmSyncSidebar();
    });
  }).observe(document.body, { childList: true, subtree: true });
}

if (window.cmSyncSidebar) {
  window.cmSyncSidebar();
}
</script>"""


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
