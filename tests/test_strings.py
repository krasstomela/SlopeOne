import json
import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"


def load(lang):
    return json.loads((WEB / "strings" / f"{lang}.json").read_text())


def test_languages_have_the_same_keys_and_placeholders():
    en, tr = load("en"), load("tr")
    assert en.keys() == tr.keys()
    for key in en:
        assert re.findall(r"\{\d\}", en[key]) == re.findall(r"\{\d\}", tr[key]), key


def test_every_error_and_stage_has_text():
    en = load("en")
    for code in ["bad_url", "url_or_file", "not_audio", "too_long", "too_big", "playlist", "download_failed", "no_notes", "no_voice", "crashed", "failed", "upload_gone", "network"]:
        assert f"error_{code}" in en
    for stage in ["download", "decode", "separate", "melody", "cover", "transcribe", "sheet", "pdf", "audio"]:
        assert f"stage_{stage}" in en


def test_app_uses_only_known_keys():
    en = load("en")
    used = set(re.findall(r"\bt\('([a-zA-Z_]+)'", (WEB / "app.js").read_text()))
    assert used - en.keys() == set()
