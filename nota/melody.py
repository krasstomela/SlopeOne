"""Melody and chords: the singer's tune for the right hand, the song's chords
for the left hand.

`sung_notes` follows the pitch of the separated voice (pYIN) and cuts it into
notes: where the pitch moves to another note, where the voice stops, and
where the loudness dips between two syllables sung on the same note.

`accompaniment_chroma` measures the notes sounding in the accompaniment; `lead_sheet`
finds which major or minor chord fits each beat, picks one chord per half
bar and writes the sheet: the tune (moved by octaves to where the right hand
reads it, in plain eighth-note rhythms) over easy left-hand chords, with the
chord names. Everything except the two audio functions is plain numpy and
tested.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .notation import (
    UNITS_PER_BEAT,
    BeatGrid,
    GridNote,
    Key,
    Note,
    Sheet,
    bar_shift,
    detect_key,
    detect_meter,
    guess_beats,
    hand_events,
    normalize_beats,
    quantize,
    spell,
)

# ---------------------------------------------------------------------------
# The sung melody

PITCH_SR = 22050
HOP = 256  # frames of 11.6 ms
GATE_DB = -30.0  # quieter than this below the voice's loud parts: silence or leftovers of other instruments
MIN_NOTE = 0.11  # seconds
JUMP = 0.75  # semitones away from the note's pitch that start a new note
JUMP_FRAMES = 4  # ...when they last this many frames (46 ms)
DIP_DB = 5.0  # a loudness dip this deep inside a note splits it in two


def sung_notes(voice: np.ndarray, sr: int) -> list[Note]:
    """Notes of the singing voice in a (channels, samples) or (samples,) array."""
    import librosa

    y = voice.mean(axis=0) if voice.ndim == 2 else voice
    y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=PITCH_SR)
    f0, voiced, _ = librosa.pyin(y, fmin=65.0, fmax=1050.0, sr=PITCH_SR, frame_length=2048, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0][: len(f0)]
    pitch = librosa.hz_to_midi(np.where(voiced, f0, np.nan))
    return notes_from_pitch(pitch, rms, HOP / PITCH_SR)


def notes_from_pitch(pitch: np.ndarray, rms: np.ndarray, frame: float) -> list[Note]:
    """Cut a frame-by-frame pitch track (MIDI numbers, NaN where unvoiced) into notes.

    `rms` is the loudness of each frame and `frame` the seconds per frame.
    """
    pitch = np.asarray(pitch, dtype=float)
    db = 20 * np.log10(np.asarray(rms, dtype=float) + 1e-9)
    if not np.isfinite(pitch).any():
        return []
    loud = db >= np.percentile(db[np.isfinite(pitch)], 90) + GATE_DB
    pitch = np.where(loud, _median_filter(pitch, 5), np.nan)
    segments = _segments(pitch)
    segments = [part for seg in segments for part in _split_at_dips(seg, db)]
    pieces = []  # (note, is a glide)
    for start, end in segments:
        seconds = (end - start) * frame
        # The middle of a note is steadier than its start (scoops) and end.
        body = pitch[start + (end - start) // 4 : end - (end - start) // 4 + 1]
        frames = np.arange(start, end)[np.isfinite(pitch[start:end])]
        slope = np.polyfit(frames * frame, pitch[frames], 1)[0] if len(frames) >= 3 else np.inf
        note = Note(int(round(float(np.nanmedian(body)))), start * frame, end * frame, 80)
        pieces.append((note, seconds < GLIDE and abs(slope) > SLIDE))
    return _absorb_glides(_join_glides(pieces))


GLIDE = 0.25  # seconds: a shorter piece whose pitch keeps moving...
SLIDE = 6.0  # ...by this many semitones a second is a slide, not a note


def _join_glides(pieces: list[tuple[Note, bool]]) -> list[tuple[Note, bool]]:
    """A slide comes out as several short pieces in a row: one slide."""
    out: list[tuple[Note, bool]] = []
    for note, glide in pieces:
        if glide and out and out[-1][1] and note.start - out[-1][0].end < 0.03:
            last = out[-1][0]
            out[-1] = (Note(note.pitch, last.start, note.end, note.velocity), True)
        else:
            out.append((note, glide))
    return out


def _absorb_glides(pieces: list[tuple[Note, bool]]) -> list[Note]:
    """Slides into a note (scoops) and out of it (fall-offs) become part of the
    note they touch; short pieces left alone are dropped."""
    notes = [n for n, _ in pieces]
    keep = [not glide for _, glide in pieces]
    for i, (n, glide) in enumerate(pieces):
        if not glide:
            continue
        if i + 1 < len(notes) and keep[i + 1] and notes[i + 1].start - n.end < 0.03:
            nxt = notes[i + 1]
            notes[i + 1] = Note(nxt.pitch, n.start, nxt.end, nxt.velocity)
        elif i > 0 and keep[i - 1] and n.start - notes[i - 1].end < 0.03:
            prev = notes[i - 1]
            notes[i - 1] = Note(prev.pitch, prev.start, n.end, prev.velocity)
    out: list[Note] = []
    for n, kept in zip(notes, keep):
        if not kept or n.end - n.start < MIN_NOTE:
            continue
        if out and out[-1].pitch == n.pitch and n.start - out[-1].end < 0.03 and n.end - n.start < 0.15:
            out[-1] = Note(n.pitch, out[-1].start, n.end, n.velocity)  # a sliver of the same note
            continue
        out.append(n)
    return out


def _median_filter(x: np.ndarray, size: int) -> np.ndarray:
    half = size // 2
    padded = np.concatenate([np.full(half, np.nan), x, np.full(half, np.nan)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    out = np.full(len(x), np.nan)
    has = np.isfinite(windows).sum(axis=1) > half
    out[has] = np.nanmedian(windows[has], axis=1)
    return np.where(np.isfinite(x), out, np.nan)


def _segments(pitch: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) frame ranges of steady pitch."""
    out = []
    start = None
    center = 0.0
    away = 0
    for i, p in enumerate(pitch):
        if not np.isfinite(p):
            if start is not None:
                out.append((start, i - away))
                start = None
            continue
        if start is None:
            start, center, away = i, p, 0
            continue
        if abs(p - center) > JUMP:
            away += 1
            if away >= JUMP_FRAMES:
                out.append((start, i - away + 1))
                start, center, away = i - away + 1, p, 0
            continue
        away = 0
        center = float(np.nanmedian(pitch[max(start, i - 20) : i + 1]))
    if start is not None:
        out.append((start, len(pitch) - away))
    return [(s, e) for s, e in out if e > s]


def _split_at_dips(segment: tuple[int, int], db: np.ndarray) -> list[tuple[int, int]]:
    """Split a steady note where the loudness dips (a new syllable on the same pitch)."""
    start, end = segment
    if end - start < 12:
        return [segment]
    level = np.convolve(db[start:end], np.ones(3) / 3, mode="same")
    cuts = []
    for i in range(4, len(level) - 4):
        if level[i] == level[i - 4 : i + 5].min():
            before = level[max(0, i - 12) : i].max()
            after = level[i + 1 : i + 13].max()
            if min(before, after) - level[i] >= DIP_DB and (not cuts or i - cuts[-1] >= 8):
                cuts.append(i)
    bounds = [start] + [start + c for c in cuts] + [end]
    return list(zip(bounds[:-1], bounds[1:]))


def fix_octaves(notes: Sequence[Note]) -> list[Note]:
    """Pitch trackers sometimes jump an octave for a moment: a note far from
    the notes around it moves by octaves next to them."""
    out = list(notes)
    pitches = [n.pitch for n in notes]
    for i, n in enumerate(notes):
        around = pitches[max(0, i - 3) : i] + pitches[i + 1 : i + 4]
        if not around:
            continue
        middle = float(np.median(around))
        if abs(n.pitch - middle) > 9:
            pitch = n.pitch + 12 * int(round((middle - n.pitch) / 12))
            out[i] = Note(pitch, n.start, n.end, n.velocity)
    return out


TREBLE = (62, 81)  # D4..A5: in the treble staff or one ledger line off it


def place_melody(notes: Sequence[Note]) -> list[Note]:
    """Move the tune by whole octaves to where most of it reads in the treble
    staff, clear above the left hand's chords."""
    if not notes:
        return []
    pitches = np.array([n.pitch for n in notes])

    def fits(shift: int) -> tuple[int, int, float]:
        moved = pitches + shift
        near = int(np.sum((moved >= TREBLE[0]) & (moved <= TREBLE[1])))
        on_staff = int(np.sum((moved >= 64) & (moved <= 77)))  # E4..F5: no ledger lines
        return near, on_staff, -abs(float(np.median(moved)) - 71)

    shift = max(range(-36, 37, 12), key=fits)
    return [Note(n.pitch + shift, n.start, n.end, n.velocity) for n in notes]


# ---------------------------------------------------------------------------
# Chords

QUALITIES = {"maj": (0, 4, 7), "min": (0, 3, 7)}
CHORDS = [(root, q) for q in QUALITIES for root in range(12)]  # 24: C..B major, then C..B minor


def accompaniment_chroma(rest: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(12, frames) chromagram of the accompaniment, drums left out, and the frame times."""
    import librosa

    y = rest.mean(axis=0) if rest.ndim == 2 else rest
    y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=PITCH_SR)
    y = librosa.effects.harmonic(y, margin=2.0)
    c = librosa.feature.chroma_cqt(y=y, sr=PITCH_SR, hop_length=512)
    return c, librosa.frames_to_time(np.arange(c.shape[1]), sr=PITCH_SR, hop_length=512)


def _templates() -> np.ndarray:
    m = np.zeros((len(CHORDS), 12))
    for i, (root, q) in enumerate(CHORDS):
        for k, interval in enumerate(QUALITIES[q]):
            m[i, (root + interval) % 12] = 0.8 if k == 1 else 1.0  # root and fifth ring loudest
    return m / np.linalg.norm(m, axis=1, keepdims=True)


CHORD_FIT = 0.58


def beat_chord_fit(chroma: np.ndarray, times: np.ndarray, beats: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """How well each chord fits each beat: ((beats - 1, 24) cosine similarity,
    (beats - 1,) whether anything is playing in that beat)."""
    beats = np.asarray(beats, dtype=float)
    spans = list(zip(beats[:-1], beats[1:]))
    per_beat = np.zeros((len(spans), 12))
    for i, (a, b) in enumerate(spans):
        frames = (times >= a) & (times < b)
        if frames.any():
            per_beat[i] = chroma[:, frames].mean(axis=1)
    energy = per_beat.sum(axis=1)
    norm = per_beat / np.maximum(np.linalg.norm(per_beat, axis=1, keepdims=True), 1e-9)
    fit = norm @ _templates().T
    # Something is playing where there is sound and it sounds like a chord (noise fits every chord about 0.5).
    loud = energy > 0.05 * np.median(energy[energy > 0]) if (energy > 0).any() else energy > 0
    return fit, loud & (fit.max(axis=1) > CHORD_FIT)


IN_KEY = 0.06  # a small head start per beat for chords that belong to the key


def in_key(key: Key) -> np.ndarray:
    """1 for the six chords built on the key's scale (I ii iii IV V vi), else 0."""
    major_tonic = key.tonic if key.mode == "major" else (key.tonic + 3) % 12
    out = np.zeros(len(CHORDS))
    for degree, q in ((0, "maj"), (2, "min"), (4, "min"), (5, "maj"), (7, "maj"), (9, "min")):
        out[CHORDS.index(((major_tonic + degree) % 12, q))] = 1.0
    return out


def chord_name(index: int, key: Key) -> str:
    """A chord's name spelled for the key: Bb in F major, A# in F# major."""
    root, q = CHORDS[index]
    letter, alter, _ = spell(60 + root, key)
    return letter + {1: "#", -1: "b", 0: ""}[alter] + ("m" if q == "min" else "")


# ---------------------------------------------------------------------------
# The sheet

LOWEST_ROOT = 45  # A2: left-hand chords sit in the middle of the bass staff
STEP = 2  # the tune is written in eighth notes: sung rhythms are not exact


def lead_sheet(
    tune: Sequence[Note],
    chroma: np.ndarray,
    times: np.ndarray,
    beats: Sequence[float] | None,
    title: str,
    subtitle: str = "",
) -> Sheet:
    """The sung tune in the right hand over the song's chords in the left.

    The chords are chosen per half bar (per bar in 3/4), so the left hand
    plays a calm chord where the harmony changes and at every bar line.
    """
    tune = place_melody(fix_octaves([n for n in tune if n.end > n.start]))
    if not tune:
        raise ValueError("no voice")
    if beats is not None and len(beats) >= 4:
        grid = BeatGrid(normalize_beats(beats, tune))
    else:
        grid = guess_beats(tune)
    fit, playing = beat_chord_fit(chroma, times, grid.beats)
    fit = fit + IN_KEY * in_key(detect_key(quantize(tune, grid)))
    best = fit.argmax(axis=1)

    # Bar lines and meter from the tune plus one bass note for each run of the same chord.
    sung = quantize(tune, grid)
    bass = []
    for start, end, chord in _runs(best, playing):
        bass.append(GridNote(36 + CHORDS[chord][0], start * UNITS_PER_BEAT, end * UNITS_PER_BEAT))
    meter = detect_meter(sung + bass)
    shift = bar_shift(sung + bass, meter)
    bar = meter * UNITS_PER_BEAT
    span = bar // 2 if meter == 4 else bar

    # One chord per span: the one that fits its beats best.
    chosen: dict[int, int] = {}
    previous = None
    by_span: dict[int, list[int]] = {}
    for b in range(len(best)):
        if playing[b]:
            by_span.setdefault((b * UNITS_PER_BEAT - shift) // span, []).append(b)
    for k in sorted(by_span):
        score = fit[by_span[k]].sum(axis=0)
        if previous is not None:
            score[previous] += 0.05 * len(by_span[k])  # keep the chord when it is a near tie
        chosen[k] = previous = int(score.argmax())

    right = simplify_tune([GridNote(n.pitch, n.start - shift, n.end - shift) for n in sung])
    last = max([n.end for n in right] + [(k + 1) * span for k in chosen])
    bars = max(1, -(-last // bar))
    total = bars * bar
    spans = []  # (start, end, chord), joined within a bar
    for k in sorted(chosen):
        start, end = k * span, (k + 1) * span
        if start < 0 or start >= total:
            continue
        if spans and spans[-1][2] == chosen[k] and spans[-1][1] == start and start % bar:
            spans[-1] = (spans[-1][0], end, chosen[k])
        else:
            spans.append((start, end, chosen[k]))
    left = [GridNote(p, start, end) for start, end, chord in spans for p in triad(chord)]
    key = detect_key(right + left)
    symbols = []
    for i, (start, end, chord) in enumerate(spans):
        if i == 0 or spans[i - 1][2] != chord or spans[i - 1][1] != start:
            symbols.append((start, chord_name(chord, key)))
    return Sheet(
        title=title,
        subtitle=subtitle,
        beats_per_bar=meter,
        bpm=round(grid.bpm),
        key=key,
        bars=bars,
        right=hand_events(right, total, keep="top"),
        left=hand_events(left, total, keep="bottom"),
        chords=symbols,
    )


def _runs(chords: np.ndarray, playing: np.ndarray) -> list[tuple[int, int, int]]:
    """(first beat, end beat, chord) for each run of the same chord."""
    runs: list[tuple[int, int, int]] = []
    for b, chord in enumerate(chords):
        if not playing[b]:
            continue
        if runs and runs[-1][2] == chord and runs[-1][1] == b:
            runs[-1] = (runs[-1][0], b + 1, int(chord))
        else:
            runs.append((b, b + 1, int(chord)))
    return runs


def triad(chord: int) -> list[int]:
    root, q = CHORDS[chord]
    low = LOWEST_ROOT + (root - LOWEST_ROOT) % 12
    return [low + i for i in QUALITIES[q]]


def simplify_tune(notes: Sequence[GridNote]) -> list[GridNote]:
    """One line of eighth notes: starts and ends on the eighth grid, one note
    at a time, and gaps shorter than a beat closed (sung notes end early)."""
    line: list[GridNote] = []
    for n in sorted(notes, key=lambda n: (n.start, -n.end)):
        start = int(np.floor(n.start / STEP + 0.5)) * STEP
        end = max(int(np.floor(n.end / STEP + 0.5)) * STEP, start + STEP)
        if line and line[-1].start == start:
            continue  # two notes on one eighth: keep the longer, sorted first
        line.append(GridNote(n.pitch, start, end))
    for i in range(len(line) - 1):
        nxt = line[i + 1].start
        if line[i].end > nxt or nxt - line[i].end < UNITS_PER_BEAT:
            line[i] = GridNote(line[i].pitch, line[i].start, nxt)
    return line
