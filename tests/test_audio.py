import shutil
import subprocess

import pretty_midi
import pytest

from nota import audio, notation
from nota.notation import Event, Key, Sheet


def sheet(bpm=120):
    # One 4/4 bar: C5 D5 on the first two beats over a held C3, then a two-beat rest.
    right = [Event(0, 4, (72,)), Event(4, 4, (74,)), Event(8, 8, ())]
    left = [Event(0, 8, (48, 55)), Event(8, 8, ())]
    return Sheet("Test", "", 4, bpm, Key(0, "major", 0), 1, right, left)


def test_sheet_midi_plays_the_written_notes_at_the_written_tempo(tmp_path):
    audio.write_midi(sheet(bpm=120), tmp_path / "s.mid")
    pm = pretty_midi.PrettyMIDI(str(tmp_path / "s.mid"))
    notes = sorted((round(n.start, 3), round(n.end, 3), n.pitch) for n in pm.instruments[0].notes)
    assert notes == [(0.0, 0.5, 72), (0.0, 1.0, 48), (0.0, 1.0, 55), (0.5, 1.0, 74)]
    assert pm.get_end_time() == pytest.approx(1.0 + audio.TAIL)


@pytest.mark.skipif(not audio.available(), reason="needs fluidsynth, ffmpeg and a General MIDI sound font")
def test_render_makes_aac_audio(tmp_path):
    out = tmp_path / "sheet.m4a"
    assert audio.render(sheet(), out)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name:format=duration", "-of", "default=nw=1", str(out)],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "codec_name=aac" in probe
    seconds = float(probe.split("duration=")[1].split()[0])
    assert 2.0 < seconds < 6.0  # one bar at 120 BPM, then the notes ring out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sheet.m4a"]  # no temporary files left


def test_render_without_fluidsynth_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert not audio.render(sheet(), tmp_path / "sheet.m4a")
    assert not (tmp_path / "sheet.m4a").exists()


def test_an_arrangement_plays_every_written_note(tmp_path):
    played = [notation.Note(60 + i % 5, i * 0.5, i * 0.5 + 0.45) for i in range(16)]
    played += [notation.Note(43, i * 2.0, i * 2.0 + 1.9) for i in range(4)]
    written = notation.arrange(played, [i * 0.5 for i in range(20)], title="x")
    audio.write_midi(written, tmp_path / "s.mid")
    pm = pretty_midi.PrettyMIDI(str(tmp_path / "s.mid"))
    assert sorted(n.pitch for n in pm.instruments[0].notes) == sorted(n.pitch for n in played)
