"""MusicXML -> PDF.

Verovio lays the score out as one SVG per A4 page, cairosvg turns each page
into PDF and pypdf joins them. Verovio's SVG names two fonts: Leipzig (music
symbols inside text, such as the note in the tempo mark) and Times (titles and
words). Both come with Verovio as web fonts that cairo cannot read, so they
are converted once into a font folder that a private fontconfig file points
to. That way the PDF looks the same on a server with no fonts installed.
"""

from __future__ import annotations

import base64
import io
import os
import re
from pathlib import Path

# Sizes are in tenths of a millimetre (A4).
OPTIONS = {
    "pageWidth": 2100,
    "pageHeight": 2970,
    "pageMarginTop": 120,
    "pageMarginBottom": 120,
    "pageMarginLeft": 150,
    "pageMarginRight": 150,
    "scale": 42,
    "breaks": "auto",
    "adjustPageHeight": False,
    "header": "auto",
    "footer": "none",
    "spacingSystem": 12,
    "spacingStaff": 10,
    "justifyVertically": False,
}

FONT_FILES = {"Leipzig.css": "Leipzig", "Liberation.css": "Liberation"}
TEXT_FAMILY = "Liberation Serif"  # the family inside Verovio's Liberation font


def _verovio_data() -> Path:
    import verovio

    return Path(verovio.__file__).resolve().parent / "data"


def prepare_fonts(cache_dir: str | Path) -> Path:
    """Unpack Verovio's fonts into `cache_dir/fonts` and point fontconfig at
    them. Must run before cairo draws any text; safe to call again."""
    from fontTools.ttLib import TTFont

    font_dir = Path(cache_dir).resolve() / "fonts"
    font_dir.mkdir(parents=True, exist_ok=True)
    data = _verovio_data()
    for css, name in FONT_FILES.items():
        faces = re.findall(r"@font-face\s*{(.*?)}", (data / css).read_text(), re.S)
        for i, face in enumerate(faces):
            out = font_dir / f"{name}-{i}.ttf"
            if out.exists():
                continue
            font = TTFont(io.BytesIO(base64.b64decode(re.search(r"base64,([^)]+)\)", face).group(1))))
            font.flavor = None  # woff2 -> plain TrueType/OpenType
            tmp = out.with_suffix(".tmp")
            font.save(tmp)
            tmp.replace(out)
    conf = font_dir / "fonts.conf"
    aliases = "".join(
        f'<alias binding="same"><family>{family}</family><prefer><family>{TEXT_FAMILY}</family></prefer></alias>'
        for family in ("Times", "serif", "Liberation")
    )
    text = (
        '<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>'
        '<include ignore_missing="yes">/etc/fonts/fonts.conf</include>'
        f"<dir>{font_dir}</dir><cachedir>{font_dir / 'cache'}</cachedir>{aliases}</fontconfig>"
    )
    if not conf.exists() or conf.read_text() != text:
        conf.write_text(text)
    os.environ["FONTCONFIG_FILE"] = str(conf)
    return font_dir


_TEXT_CHARS: set[int] | None = None


def printable(text: str) -> str:
    """Drop characters the title font cannot draw (emoji, other scripts)."""
    global _TEXT_CHARS
    if _TEXT_CHARS is None:
        from fontTools.ttLib import TTFont

        face = re.findall(r"base64,([^)]+)\)", (_verovio_data() / "Liberation.css").read_text())[0]
        _TEXT_CHARS = set(TTFont(io.BytesIO(base64.b64decode(face))).getBestCmap())
    kept = "".join(c for c in text if ord(c) in _TEXT_CHARS or c.isspace())
    return re.sub(r"\s+", " ", kept).strip(" -|·")


def musicxml_to_svgs(musicxml: str | Path) -> list[str]:
    import verovio

    tk = verovio.toolkit()
    tk.setOptions(OPTIONS)
    if not tk.loadFile(str(musicxml)):
        raise RuntimeError("Verovio could not read the MusicXML file")
    return [tk.renderToSVG(page) for page in range(1, tk.getPageCount() + 1)]


def svgs_to_pdf(svgs: list[str], out: str | Path) -> int:
    import cairosvg
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    # cairosvg sizes are CSS pixels (96 per inch); the PDF gets 72 points per inch.
    width_px = OPTIONS["pageWidth"] / 254 * 96  # tenths of a mm -> px
    height_px = OPTIONS["pageHeight"] / 254 * 96
    for svg in svgs:
        page_pdf = cairosvg.svg2pdf(bytestring=svg.encode("utf-8"), output_width=width_px, output_height=height_px)
        for page in PdfReader(io.BytesIO(page_pdf)).pages:
            writer.add_page(page)
    with open(out, "wb") as fh:
        writer.write(fh)
    return len(svgs)


def musicxml_to_pdf(musicxml: str | Path, out: str | Path, cache_dir: str | Path) -> int:
    """Render a MusicXML file to a PDF; returns the number of pages."""
    prepare_fonts(cache_dir)
    return svgs_to_pdf(musicxml_to_svgs(musicxml), out)
