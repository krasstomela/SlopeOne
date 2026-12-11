"""Turn played notes (in seconds) into a two-staff piano score.

The steps, in order:

1. Map seconds to beats with the song's beat grid and snap every note to a
   sixteenth-note grid.
2. Find the meter (3 or 4 beats per bar), where the bars start (the
   downbeat) and the key.
3. Split the notes between the right hand (treble staff) and the left hand
   (bass staff).
4. Turn each hand into one stream of chords and rests, so every staff reads
   as a single voice.
5. Cut every chord and rest into lengths that can be written down, tied
   across beats and bar lines, and build a music21 score from them.

Everything here is pure Python and numpy except `to_music21`, so the rules
can be tested without audio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

UNITS_PER_BEAT = 4  # the grid: sixteenth notes in a quarter-note beat
MAX_CHORD = 4  # notes kept per hand at one moment
HAND_SPAN = 16  # semitones one hand may cover in a chord (a tenth)
SPLIT = 60  # middle C: notes from here up start in the right hand


@dataclass(frozen=True)
class Note:
    pitch: int  # MIDI note number
    start: float  # seconds
    end: float  # seconds
    velocity: int = 80


@dataclass(frozen=True)
class GridNote:
    pitch: int
    start: int  # grid units (sixteenths) from the first bar line
    end: int
    velocity: int = 80


@dataclass(frozen=True)
class Event:
    """One chord, single note or rest in one hand, in grid units."""

    start: int
    length: int
    pitches: tuple[int, ...] = ()  # empty: a rest

    @property
    def end(self) -> int:
        return self.start + self.length

    @property
    def is_rest(self) -> bool:
        return not self.pitches


@dataclass(frozen=True)
class Key:
    tonic: int  # pitch class 0-11
    mode: str  # "major" or "minor"
    fifths: int  # sharps (+) or flats (-) in the key signature

    @property
    def name(self) -> str:
        names = MAJOR_TONICS if self.mode == "major" else MINOR_TONICS
        return f"{names[self.fifths + 7]} {self.mode}"


@dataclass
class Sheet:
    title: str
    subtitle: str
    beats_per_bar: int
    bpm: float
    key: Key
    bars: int
    right: list[Event]
    left: list[Event]
    chords: list[tuple[int, str]] = field(default_factory=list)  # (unit, name) where a chord symbol goes

    @property
    def bar_units(self) -> int:
        return self.beats_per_bar * UNITS_PER_BEAT


# ---------------------------------------------------------------------------
# Beats


class BeatGrid:
    """Maps seconds to beats along the beat times found in the audio."""

    def __init__(self, beats: Sequence[float]):
        beats = np.asarray(sorted(beats), dtype=float)
        if len(beats) < 2:
            raise ValueError("need at least two beats")
        self.beats = beats

    @classmethod
    def from_tempo(cls, bpm: float, start: float, end: float) -> "BeatGrid":
        period = 60.0 / bpm
        count = max(2, int(np.ceil((end - start) / period)) + 2)
        return cls(start + period * np.arange(count))

    @property
    def period(self) -> float:
        return float(np.median(np.diff(self.beats)))

    @property
    def bpm(self) -> float:
        return 60.0 / self.period

    def to_beats(self, seconds: float) -> float:
        b = self.beats
        if seconds <= b[0]:
            return (seconds - b[0]) / (b[1] - b[0])
        if seconds >= b[-1]:
            return len(b) - 1 + (seconds - b[-1]) / (b[-1] - b[-2])
        return float(np.interp(seconds, b, np.arange(len(b))))


def normalize_beats(beats: Sequence[float], notes: Sequence[Note], low_bpm: float = 60, high_bpm: float = 160) -> np.ndarray:
    """Bring the beat grid into a readable tempo range.

    Beat trackers often lock onto eighth notes (tempo doubled) or half notes
    (tempo halved). Above `high_bpm` every other beat is dropped, keeping the
    half where more notes start; below `low_bpm` a beat is added between each.
    """
    beats = np.asarray(sorted(beats), dtype=float)
    if len(beats) < 4:
        return beats
    onsets = np.array([n.start for n in notes], dtype=float)
    while 60.0 / np.median(np.diff(beats)) > high_bpm and len(beats) >= 8:
        halves = [beats[0::2], beats[1::2]]
        tolerance = np.median(np.diff(beats)) / 4
        hits = [_hits(h, onsets, tolerance) for h in halves]
        beats = halves[int(np.argmax(hits))]
    while 60.0 / np.median(np.diff(beats)) < low_bpm:
        mids = (beats[:-1] + beats[1:]) / 2
        beats = np.sort(np.concatenate([beats, mids]))
    return beats


def _hits(beats: np.ndarray, onsets: np.ndarray, tolerance: float) -> int:
    if len(onsets) == 0:
        return 0
    idx = np.clip(np.searchsorted(beats, onsets), 1, len(beats) - 1)
    nearest = np.minimum(np.abs(onsets - beats[idx - 1]), np.abs(onsets - beats[idx]))
    return int(np.sum(nearest < tolerance))


def guess_beats(notes: Sequence[Note], bpm: float = 100.0) -> BeatGrid:
    """A steady grid from the first note on, for when no beats were found."""
    start = min(n.start for n in notes)
    end = max(n.end for n in notes)
    return BeatGrid.from_tempo(bpm, start, end)


# ---------------------------------------------------------------------------
# Grid, bars and key


def quantize(notes: Iterable[Note], grid: BeatGrid) -> list[GridNote]:
    out = []
    for n in notes:
        start = round(grid.to_beats(n.start) * UNITS_PER_BEAT)
        end = round(grid.to_beats(n.end) * UNITS_PER_BEAT)
        out.append(GridNote(n.pitch, start, max(end, start + 1), n.velocity))
    return out


def bar_phase(notes: Sequence[GridNote], beats_per_bar: int) -> int:
    """Which beat (0..beats_per_bar-1, counted from beat 0) starts the bars.

    Long notes, bass notes and changes of the bass note tend to fall on the
    first beat of a bar, so the beat phase where most of them land wins. A
    half-bar shift often scores about the same, so the first bass note of the
    piece (an upbeat is rarely a bass note) tips the balance.
    """
    beat = UNITS_PER_BEAT
    scores = np.zeros(beats_per_bar)
    bass: dict[int, int] = {}
    for n in notes:
        if n.pitch < 55:
            bass[n.start] = min(bass.get(n.start, 128), n.pitch)
        if n.start % beat:
            continue
        weight = 1.0 + 0.5 * min((n.end - n.start) / beat, 4)
        if n.pitch < 55:
            weight += 1.5
        scores[(n.start // beat) % beats_per_bar] += weight
    previous = None
    for start in sorted(bass):
        if bass[start] != previous and start % beat == 0:
            scores[(start // beat) % beats_per_bar] += 2.0
        previous = bass[start]
    on_beat = [s for s in sorted(bass) if s % beat == 0]
    if on_beat:
        scores[(on_beat[0] // beat) % beats_per_bar] += 0.25 * scores.max()
    return int(np.argmax(scores))


def detect_meter(notes: Sequence[GridNote]) -> int:
    """3 (waltz time) or 4 beats per bar.

    Two things mark the first beat of a bar: a deep bass note (the "oom" of
    oom-pah-pah) and a long note. Each beat gets how far its lowest note lies
    below the usual low notes, and its longest note. In 4/4 these repeat every
    4 (and 2) beats, in 3/4 every 3. For each meter the beats in its strongest
    position are compared with the average beat; 3 wins only when clearly
    ahead, since most songs are in 4/4.
    """
    beat = UNITS_PER_BEAT
    starts: dict[int, list[GridNote]] = {}
    for n in notes:
        if n.start % beat == 0:
            starts.setdefault(n.start // beat, []).append(n)
    if not starts:
        return 4
    first = min(starts)
    size = max(starts) - first + 1
    if size < 6 * 4:  # too short to tell
        return 4
    lowest = np.full(size, np.nan)
    longest = np.zeros(size)
    for b, group in starts.items():
        lowest[b - first] = min(n.pitch for n in group)
        longest[b - first] = max(min((n.end - n.start) / beat, 4) for n in group)
    depth = np.nan_to_num(np.maximum(0, np.nanpercentile(lowest, 75) - lowest))
    accents = sum(f / f.mean() for f in (depth, longest) if f.mean() > 0)
    if not np.any(accents):
        return 4

    def lift(period: int) -> float:
        return max(accents[p::period].mean() for p in range(period)) / accents.mean()

    three, four = lift(3), lift(4)
    return 3 if three > 1.3 and three > 1.2 * four else 4


def bar_shift(notes: Sequence[GridNote], beats_per_bar: int) -> int:
    """Units to subtract so that 0 is the bar line before the first note."""
    bar = beats_per_bar * UNITS_PER_BEAT
    phase = bar_phase(notes, beats_per_bar) * UNITS_PER_BEAT
    first = min(n.start for n in notes)
    return phase + ((first - phase) // bar) * bar


def align_to_bars(notes: Sequence[GridNote], beats_per_bar: int) -> list[GridNote]:
    """Shift the notes so that 0 is the bar line before the first note."""
    if not notes:
        return []
    shift = bar_shift(notes, beats_per_bar)
    return [GridNote(n.pitch, n.start - shift, n.end - shift, n.velocity) for n in notes]


# Krumhansl-Kessler key profiles.
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
# Key signature of the major key on each pitch class (6 flats for F#/Gb).
MAJOR_FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: -6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}
# Tonic names by fifths + 7 (index 0 = 7 flats).
MAJOR_TONICS = ["Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#"]
MINOR_TONICS = ["Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#", "G#", "D#", "A#"]


def detect_key(notes: Sequence[GridNote]) -> Key:
    hist = np.zeros(12)
    for n in notes:
        hist[n.pitch % 12] += n.end - n.start
    if not hist.any():
        return Key(0, "major", 0)
    best = None
    for tonic in range(12):
        for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            score = np.corrcoef(hist, np.roll(profile, tonic))[0, 1]
            if best is None or score > best[0]:
                best = (score, tonic, mode)
    _, tonic, mode = best
    fifths = MAJOR_FIFTHS[tonic if mode == "major" else (tonic + 3) % 12]
    return Key(tonic, mode, fifths)


# ---------------------------------------------------------------------------
# Spelling

STEPS = "CDEFGAB"
NATURAL_PC = [0, 2, 4, 5, 7, 9, 11]
# Letter names above the tonic for each semitone above it. Major: #1 b3 #4 b6 b7;
# minor: b2 and raised 3, 4, 6, 7 (as in harmonic and melodic minor).
MAJOR_LETTERS = [0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6]
MINOR_LETTERS = [0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6]


def spell(pitch: int, key: Key) -> tuple[str, int, int]:
    """(letter, alteration, octave) for a MIDI pitch in a key."""
    names = MAJOR_TONICS if key.mode == "major" else MINOR_TONICS
    tonic_letter = STEPS.index(names[key.fifths + 7][0])
    interval = (pitch - key.tonic) % 12
    letters = MAJOR_LETTERS if key.mode == "major" else MINOR_LETTERS
    step = (tonic_letter + letters[interval]) % 7
    alter = (pitch % 12 - NATURAL_PC[step] + 6) % 12 - 6
    if abs(alter) > 1:  # avoid double sharps and flats
        direction = -1 if key.fifths < 0 else 1
        for candidate in range(7):
            a = (pitch % 12 - NATURAL_PC[candidate] + 6) % 12 - 6
            if a == 0 or a == direction:
                step, alter = candidate, a
                if a == 0:
                    break
    octave = (pitch - alter) // 12 - 1
    return STEPS[step], alter, octave


# ---------------------------------------------------------------------------
# Hands


def split_hands(notes: Sequence[GridNote]) -> tuple[list[GridNote], list[GridNote]]:
    """Right-hand and left-hand notes.

    Notes from middle C up start in the right hand. A chord one hand cannot
    reach gives its outer notes to the other hand when that hand can take them.
    """
    groups: dict[int, list[GridNote]] = {}
    for n in notes:
        groups.setdefault(n.start, []).append(n)
    right: list[GridNote] = []
    left: list[GridNote] = []
    for start in sorted(groups):
        group = sorted(groups[start], key=lambda n: n.pitch)
        rh = [n for n in group if n.pitch >= SPLIT]
        lh = [n for n in group if n.pitch < SPLIT]
        while len(rh) > 1 and _span(rh) > HAND_SPAN and rh[0].pitch < 67 and _span(lh + rh[:1]) <= HAND_SPAN:
            lh.append(rh.pop(0))
        while len(lh) > 1 and _span(lh) > HAND_SPAN and lh[-1].pitch >= 52 and _span(lh[-1:] + rh) <= HAND_SPAN:
            rh.insert(0, lh.pop())
        right += rh
        left += lh
    return right, left


def _span(notes: Sequence[GridNote]) -> int:
    if not notes:
        return 0
    pitches = [n.pitch for n in notes]
    return max(pitches) - min(pitches)


def hand_events(notes: Sequence[GridNote], total: int, keep: str) -> list[Event]:
    """One stream of chords and rests from 0 to `total` for one hand.

    Notes starting together become a chord that lasts until the next chord
    starts or its longest note ends. A one-sixteenth gap after a chord is
    closed so the staff is not peppered with tiny rests. `keep` says which
    notes survive in a chord that is too big: "top" for the right hand
    (melody on top), "bottom" for the left hand (bass at the bottom).
    """
    groups: dict[int, list[GridNote]] = {}
    for n in notes:
        if n.start < total:
            groups.setdefault(n.start, []).append(n)
    starts = sorted(groups)
    events: list[Event] = []
    pos = 0
    for i, start in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else total
        end = max(n.end for n in groups[start])
        if end - start >= UNITS_PER_BEAT:  # note ends are less exact than starts: round long ones to an eighth
            end = start + max(UNITS_PER_BEAT, int(np.floor((end - start) / 2 + 0.5)) * 2)
        end = min(end, nxt, total)
        pitches = sorted({n.pitch for n in groups[start]})
        if len(pitches) > MAX_CHORD:
            pitches = pitches[-MAX_CHORD:] if keep == "top" else pitches[:MAX_CHORD]
        gap = start - pos
        if gap > 0:
            if gap == 1 and events and not events[-1].is_rest:
                last = events.pop()
                events.append(Event(last.start, last.length + 1, last.pitches))
            else:
                events.append(Event(pos, gap, ()))
        events.append(Event(start, end - start, tuple(pitches)))
        pos = end
    if pos < total:
        events.append(Event(pos, total - pos, ()))
    return events


# ---------------------------------------------------------------------------
# Writable lengths

WRITABLE = {1, 2, 3, 4, 6, 8, 12, 16}  # 16th, 8th, dotted 8th, quarter, dotted quarter, half, dotted half, whole


def writable(start: int, length: int, beats_per_bar: int) -> bool:
    """Whether a note of `length` units starting `start` units into a bar can be
    written as one note without hiding a beat."""
    bar = beats_per_bar * UNITS_PER_BEAT
    beat = UNITS_PER_BEAT
    if length not in WRITABLE or start + length > bar:
        return False
    if length < beat:  # shorter than a beat: stays inside its beat
        return start // beat == (start + length - 1) // beat
    if start % beat:  # a beat or longer: starts on a beat
        return False
    if beats_per_bar == 4:
        mid = bar // 2
        if length == 16 or length == 12:
            return start == 0
        if length == 8:
            return start % mid == 0
        if length == 6:  # dotted quarter: not across the middle of the bar
            return start + length <= mid or start >= mid
    return True


def cut(start: int, length: int, beats_per_bar: int) -> list[tuple[int, int]]:
    """Split a note (in units from the first bar line) into writable pieces,
    at bar lines first, then at the strongest beat inside it."""
    bar = beats_per_bar * UNITS_PER_BEAT
    pieces: list[tuple[int, int]] = []
    pos, end = start, start + length
    while pos < end:
        bar_start = (pos // bar) * bar
        seg_end = min(end, bar_start + bar)
        pieces += [(bar_start + s, n) for s, n in _cut_in_bar(pos - bar_start, seg_end - pos, beats_per_bar)]
        pos = seg_end
    return pieces


def _cut_in_bar(start: int, length: int, beats_per_bar: int) -> list[tuple[int, int]]:
    if writable(start, length, beats_per_bar):
        return [(start, length)]
    end = start + length
    best, best_strength = None, -1
    for point in range(start + 1, end):
        strength = _strength(point, beats_per_bar)
        if strength > best_strength:
            best, best_strength = point, strength
    return _cut_in_bar(start, best - start, beats_per_bar) + _cut_in_bar(best, end - best, beats_per_bar)


def _strength(point: int, beats_per_bar: int) -> int:
    beat = UNITS_PER_BEAT
    if beats_per_bar == 4 and point == 2 * beat:
        return 4
    if point % beat == 0:
        return 3
    if point % (beat // 2) == 0:
        return 2
    return 1


# ---------------------------------------------------------------------------
# Whole pipeline


def arrange(
    notes: Sequence[Note],
    beats: Sequence[float] | None,
    title: str,
    subtitle: str = "",
    beats_per_bar: int | None = None,
) -> Sheet:
    """Notes in seconds plus the audio's beat times -> a two-hand sheet.

    `beats_per_bar` is 3 or 4; None finds it from the notes."""
    notes = [n for n in notes if 21 <= n.pitch <= 108 and n.end > n.start]
    if not notes:
        raise ValueError("no notes to write")
    if beats is not None and len(beats) >= 4:
        grid = BeatGrid(normalize_beats(beats, notes))
    else:
        grid = guess_beats(notes)
    grid_notes = quantize(notes, grid)
    beats_per_bar = beats_per_bar or detect_meter(grid_notes)
    grid_notes = align_to_bars(grid_notes, beats_per_bar)
    key = detect_key(grid_notes)
    right, left = split_hands(grid_notes)
    bar = beats_per_bar * UNITS_PER_BEAT
    last = max(n.end for n in grid_notes)
    bars = max(1, -(-last // bar))
    total = bars * bar
    return Sheet(
        title=title,
        subtitle=subtitle,
        beats_per_bar=beats_per_bar,
        bpm=round(grid.bpm),
        key=key,
        bars=bars,
        right=hand_events(right, total, keep="top"),
        left=hand_events(left, total, keep="bottom"),
    )


def to_music21(sheet: Sheet):
    """Build a music21 Score (one piano, two staves) from a sheet."""
    from music21 import bar as m21bar
    from music21 import chord, clef, harmony, instrument, key, layout, metadata, meter, note, pitch, stream, tempo, tie
    from music21.stream import makeNotation

    def make_pitch(midi: int) -> "pitch.Pitch":
        step, alter, octave = spell(midi, sheet.key)
        p = pitch.Pitch(step=step, octave=octave)
        if alter:
            p.accidental = pitch.Accidental(alter)
        return p

    score = stream.Score()
    score.metadata = metadata.Metadata()
    # Verovio prints the movement title as the heading and the composer on the right.
    score.metadata.movementName = sheet.title
    if sheet.subtitle:
        score.metadata.composer = sheet.subtitle
    bar_units = sheet.bar_units
    staves = []
    for events, staff_clef, name in ((sheet.right, clef.TrebleClef(), "RH"), (sheet.left, clef.BassClef(), "LH")):
        part = stream.PartStaff(id=name)
        measures = [stream.Measure(number=i + 1) for i in range(sheet.bars)]
        first = measures[0]
        piano = instrument.Piano()
        piano.partName = piano.partAbbreviation = piano.instrumentName = piano.instrumentAbbreviation = None
        part.insert(0, piano)
        first.insert(0, staff_clef)
        first.insert(0, key.KeySignature(sheet.key.fifths))
        first.insert(0, meter.TimeSignature(f"{sheet.beats_per_bar}/4"))
        if name == "RH":
            first.insert(0, tempo.MetronomeMark(number=sheet.bpm, referent=note.Note(type="quarter")))
        else:
            # Chord symbols go with the left hand, which plays a chord wherever one
            # starts: Verovio ignores <offset>, so a symbol must sit at a note.
            # They print between the staves, over the chords they name.
            for unit, label in sheet.chords:
                if 0 <= unit < sheet.bars * bar_units:
                    measures[unit // bar_units].insert((unit % bar_units) / UNITS_PER_BEAT, chord_symbol(label))
        for ev in events:
            pieces = cut(ev.start, ev.length, sheet.beats_per_bar)
            for i, (start, length) in enumerate(pieces):
                ql = length / UNITS_PER_BEAT
                if ev.is_rest:
                    obj = note.Rest(quarterLength=ql)
                    if length == bar_units:
                        obj.fullMeasure = True
                elif len(ev.pitches) == 1:
                    obj = note.Note(make_pitch(ev.pitches[0]), quarterLength=ql)
                else:
                    obj = chord.Chord([make_pitch(p) for p in ev.pitches], quarterLength=ql)
                if not ev.is_rest and len(pieces) > 1:
                    obj.tie = tie.Tie("start" if i == 0 else "stop" if i == len(pieces) - 1 else "continue")
                measures[start // bar_units].insert((start % bar_units) / UNITS_PER_BEAT, obj)
        measures[-1].rightBarline = m21bar.Barline("final")
        for m in measures:
            part.append(m)
        part.makeBeams(inPlace=True)
        makeNotation.makeAccidentalsInMeasureStream(
            part, useKeySignature=key.KeySignature(sheet.key.fifths), cautionaryPitchClass=False, cautionaryNotImmediateRepeat=False
        )
        staves.append(part)
    for part in staves:
        score.insert(0, part)
    score.insert(0, layout.StaffGroup(staves, symbol="brace", barTogether=True))
    return score


def chord_symbol(label: str):
    """A music21 chord symbol from a name like "F#m" or "Bb"."""
    from music21 import harmony

    minor = label.endswith("m")
    root = label[:-1] if minor else label
    return harmony.ChordSymbol(root=root.replace("b", "-") if len(root) > 1 else root, kind="minor" if minor else "major")


def write_musicxml(sheet: Sheet, path) -> None:
    score = to_music21(sheet)
    score.write("musicxml", fp=str(path), makeNotation=False)


def notes_from_midi(path) -> list[Note]:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(path))
    return [
        Note(n.pitch, float(n.start), float(n.end), n.velocity)
        for inst in pm.instruments
        if not inst.is_drum
        for n in inst.notes
    ]
