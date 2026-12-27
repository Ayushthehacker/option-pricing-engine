"""Methodology and documentation viewer (renders the Markdown files in docs/)."""

import re
from pathlib import Path

import streamlit as st

from src.utils.ui import page_header

DOCS = Path(__file__).resolve().parents[1] / "docs"
page_header("Methodology & Documentation", "Formulas, assumptions, architecture and validation", "Docs")

DOC_LINK = re.compile(r"\[([^\]]+)\]\((?!http)[^)]*\.md\)")
IMG = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<src>figures/[^)]+)\)\s*$")


def render_markdown(text: str) -> None:
    """st.markdown cannot load relative images, so render image lines with st.image."""
    buf: list[str] = []
    for line in text.splitlines():
        m = IMG.match(line.strip())
        if m and (DOCS / m["src"]).exists():
            if buf:
                st.markdown("\n".join(buf))
                buf = []
            st.image(str(DOCS / m["src"]), caption=m["alt"])
        else:
            buf.append(line)
    if buf:
        st.markdown("\n".join(buf))


FILES = [("Methodology", "methodology.md"), ("Formulas", "formulas.md"), ("Architecture", "architecture.md"),
         ("Technical report", "technical_report.md")]
tabs = st.tabs([t for t, _ in FILES])
for tab, (title, name) in zip(tabs, FILES):
    with tab:
        path = DOCS / name
        if not path.exists():
            st.warning(f"{name} not found in docs/.")
            continue
        text = path.read_text(encoding="utf-8")
        render_markdown(DOC_LINK.sub(r"**\1**", text))  # relative .md links only work on GitHub
        st.download_button(f"Download {name}", path.read_bytes(), file_name=name, mime="text/markdown", key=f"dl_{name}")
