import numpy as np
import pytest

from nota import melody, notation, separate
from nota.notation import UNITS_PER_BEAT as U
from nota.notation import GridNote, Key, Note

FRAME = 0.01


def track(*parts):
    """A pitch track and loudness from (pitch or None, seconds) parts; a pitch
    can be a (from, to) pair for a slide."""
    pitch, rms = [], []
    for value, seconds in parts:
        n = int(round(seconds / FRAME))
        if value is None:
            pitch += [np.nan] * n
            rms += [1e-4] * n
        elif isinstance(value, tuple):
            pitch += list(np.linspace(value[0], value[1], n))
            rms += [0.5] * n
        else:
            pitch += list(value + 0.3 * np.sin(np.arange(n) * 2 * np.pi * 5.5 * FRAME))  # vibrato
            rms += [0.5] * n
    return np.array(pitch), np.array(rms)


def test_sung_pitch_becomes_notes():
    pitch, rms = track((60, 0.5), ((57, 64), 0.1), (64, 0.4), (None, 0.15), (67, 0.6))
    rms[int(1.45 / FRAME) : int(1.48 / FRAME)] = 0.1  # a new syllable on the same note
    notes = melody.notes_from_pitch(pitch, rms, FRAME)
    assert [n.pitch for n in notes] == [60, 64, 67, 67]
    assert notes[1].start == pytest.approx(0.5, abs=0.06)  # the slide up belongs to the 64, within a frame or five
    assert notes[2].start == pytest.approx(1.15, abs=0.03) and notes[3].start == pytest.approx(1.47, abs=0.03)
    assert notes[3].end == pytest.approx(1.75, abs=0.03)


def test_short_blips_and_silence_are_not_notes():
    pitch, rms = track((None, 0.2), (62, 0.05), (None, 0.2), (65, 0.3))
    assert [n.pitch for n in melody.notes_from_pitch(pitch, rms, FRAME)] == [65]
    assert melody.notes_from_pitch(np.full(50, np.nan), np.full(50, 0.1), FRAME) == []


def test_sung_notes_on_real_audio():
    sr = 22050
    parts = []
    for midi in (62, 66, 69):
        t = np.arange(int(0.4 * sr)) / sr
        f = 440 * 2 ** ((midi - 69) / 12)
        tone = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3)) * 0.3
        parts += [tone, np.zeros(int(0.1 * sr))]
    notes = melody.sung_notes(np.concatenate(parts).astype(np.float32), sr)
    assert [n.pitch for n in notes] == [62, 66, 69]


def test_octave_slips_and_placement():
    notes = [Note(p, i * 0.5, i * 0.5 + 0.4) for i, p in enumerate([50, 52, 66, 54, 55, 52])]
    fixed = melody.fix_octaves(notes)
    assert [n.pitch for n in fixed] == [50, 52, 54, 54, 55, 52]
    assert [n.pitch for n in melody.place_melody(fixed)] == [62, 64, 66, 66, 67, 64]  # a low tune goes up an octave
    high = [Note(p, 0, 1) for p in (64, 67, 72, 74)]
    assert melody.place_melody(high) == high  # already in the treble staff


def test_simplify_tune_writes_one_line_of_eighths():
    notes = [GridNote(72, 1, 3), GridNote(74, 3, 4), GridNote(76, 7, 13), GridNote(71, 7, 8), GridNote(72, 20, 22)]
    line = melody.simplify_tune(notes)
    # 1-3 -> 2-4 (an eighth), the 74 also rounds to 4: one note per eighth, the longer kept;
    # the 1-unit gap after the first note is closed; a gap of a beat or more stays.
    assert [(n.pitch, n.start, n.end) for n in line] == [(72, 2, 4), (74, 4, 8), (76, 8, 14), (72, 20, 22)]


def test_chord_names_follow_the_key():
    b_flat = melody.CHORDS.index((10, "maj"))
    g_minor = melody.CHORDS.index((7, "min"))
    assert melody.chord_name(b_flat, Key(5, "major", -1)) == "Bb"
    assert melody.chord_name(b_flat, Key(6, "major", 6)) == "A#"
    assert melody.chord_name(g_minor, Key(10, "major", -2)) == "Gm"
    assert melody.in_key(Key(0, "major", 0)).sum() == 6
    assert melody.in_key(Key(9, "minor", 0))[melody.CHORDS.index((9, "min"))] == 1


PROGRESSION = [(0, "maj"), (9, "min"), (5, "maj"), (7, "maj")]  # C Am F G


def song(beat=0.5, bars=8, lead=1):
    """Chroma and a tune for a 4/4 song: one chord per bar, a quarter-note tune
    from chord tones, `lead` beats of silence before the first bar."""
    times = np.arange(0, (bars * 4 + lead + 1) * beat, 0.05)
    chroma = np.full((12, len(times)), 0.05)
    tune = []
    for bar in range(bars):
        root, q = PROGRESSION[bar % 4]
        start = (lead + bar * 4) * beat
        frames = (times >= start) & (times < start + 4 * beat)
        for interval in melody.QUALITIES[q]:
            chroma[(root + interval) % 12, frames] = 1.0
        tones = [60 + (root + i) % 12 for i in melody.QUALITIES[q]]
        for k, p in enumerate([tones[0], tones[1], tones[2], tones[1]]):
            tune.append(Note(p + 12, start + k * beat, start + (k + 1) * beat - 0.05))
    beats = np.arange(-1, bars * 4 + lead + 1) * beat
    return tune, chroma, times, beats


def test_lead_sheet_puts_the_tune_over_the_chords():
    tune, chroma, times, beats = song()
    sheet = melody.lead_sheet(tune, chroma, times, beats, title="Song", subtitle="Melody and chords")
    assert (sheet.beats_per_bar, sheet.bpm, sheet.key.name) == (4, 120, "C major")
    assert sheet.bars == 8
    assert sheet.chords == [(b * 16, name) for b, name in enumerate(["C", "Am", "F", "G"] * 2)]
    left = [e for e in sheet.left if e.pitches]
    assert [(e.start, e.length) for e in left] == [(b * 16, 16) for b in range(8)]  # a whole-bar chord per bar
    assert left[0].pitches == (48, 52, 55) and left[1].pitches == (45, 48, 52)
    right = [e for e in sheet.right if e.pitches]
    assert [e.pitches[0] for e in right[:4]] == [72, 76, 79, 76] and all(e.length == U for e in right)


def test_lead_sheet_without_singing():
    _, chroma, times, beats = song()
    with pytest.raises(ValueError, match="no voice"):
        melody.lead_sheet([], chroma, times, beats, title="x")


def test_chord_symbols_in_musicxml(tmp_path):
    tune, chroma, times, beats = song(bars=4)
    sheet = melody.lead_sheet(tune, chroma, times, beats, title="Song")
    notation.write_musicxml(sheet, tmp_path / "s.musicxml")
    text = (tmp_path / "s.musicxml").read_text()
    assert text.count("<harmony") == 4
    assert "<kind>minor</kind>" in text and "<root-step>A</root-step>" in text


# ---------------------------------------------------------------------------
# Separation


class Echo:
    """Stands in for the ONNX model: gives back the spectrogram it gets."""

    calls = 0

    def run(self, outputs, feeds):
        Echo.calls += 1
        x = feeds["input"]
        assert x.shape == (1, 4, separate.DIM_F, separate.DIM_T) and x.dtype == np.float32
        return [x]


def test_separation_windows_put_the_song_back_together(monkeypatch):
    monkeypatch.setattr(separate, "_session", lambda path: Echo())
    sr = separate.SAMPLE_RATE
    t = np.arange(int(20 * sr)) / sr
    mix = np.stack([np.sin(2 * np.pi * 440 * t), 0.5 * np.sin(2 * np.pi * 330 * t)]).astype(np.float32)
    steps = []
    out = separate.vocals(mix, "model.onnx", steps.append)
    assert out.shape == mix.shape
    assert Echo.calls == len(steps) and steps[-1] == 1.0
    middle = slice(sr, -sr)
    assert np.max(np.abs(out[:, middle] - mix[:, middle] * separate.COMPENSATE)) < 1e-3


def test_model_download_is_checked(tmp_path, monkeypatch):
    path = separate.model_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x" * separate.MODEL_SIZE)
    monkeypatch.setattr(separate.urllib.request, "urlopen", lambda *a, **k: pytest.fail("downloaded again"))
    assert separate.download(tmp_path) == path
