import numpy as np
from pypdf import PdfReader

from nota import notation, render
from nota.notation import Note


def test_printable_drops_what_the_font_cannot_draw():
    assert render.printable("Şarkı 🎹 İğne — Ödev") == "Şarkı İğne — Ödev"
    assert render.printable("  曲  ") == ""
    assert render.printable("Song | ") == "Song"


def test_pdf_from_a_sheet(tmp_path):
    beat = 0.6
    notes = [Note(60 + (i % 12), i * beat, (i + 1) * beat) for i in range(64)]
    notes += [Note(40 + (i % 5), i * 4 * beat, (i + 1) * 4 * beat) for i in range(16)]
    sheet = notation.arrange(notes, beat * np.arange(0, 70), title="Uzun şarkı")
    xml = tmp_path / "sheet.musicxml"
    notation.write_musicxml(sheet, xml)
    pdf = tmp_path / "sheet.pdf"
    pages = render.musicxml_to_pdf(xml, pdf, tmp_path / "cache")
    assert pages >= 1
    reader = PdfReader(pdf)
    assert len(reader.pages) == pages
    width, height = float(reader.pages[0].mediabox.width), float(reader.pages[0].mediabox.height)
    assert round(width) == 595 and round(height) == 842  # A4 in points
    # Verovio's fonts were unpacked for cairo.
    fonts = sorted(p.name for p in (tmp_path / "cache" / "fonts").glob("*.ttf"))
    assert fonts == ["Leipzig-0.ttf", "Liberation-0.ttf", "Liberation-1.ttf", "Liberation-2.ttf", "Liberation-3.ttf"]
