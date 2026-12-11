import numpy as np
import pytest

from nota import notation
from nota.notation import UNITS_PER_BEAT as U
from nota.notation import Event, GridNote, Key, Note

G_MAJOR = Key(7, "major", 1)
C_MAJOR = Key(0, "major", 0)
A_MINOR = Key(9, "minor", 0)
D_MINOR = Key(2, "minor", -1)
F_MAJOR = Key(5, "major", -1)
GB_MAJOR = Key(6, "major", -6)


@pytest.mark.parametrize(
    "pitch,key,expected",
    [
        (60, C_MAJOR, ("C", 0, 4)),
        (66, G_MAJOR, ("F", 1, 4)),  # F# in the key
        (65, G_MAJOR, ("F", 0, 4)),  # F natural (b7)
        (61, G_MAJOR, ("C", 1, 4)),  # C# (#4)
        (70, G_MAJOR, ("B", -1, 4)),  # Bb (b3)
        (68, A_MINOR, ("G", 1, 4)),  # leading tone of A minor
        (61, D_MINOR, ("C", 1, 4)),  # leading tone of D minor: C#, not Db
        (70, F_MAJOR, ("B", -1, 4)),
        (59, GB_MAJOR, ("C", -1, 4)),  # Cb4 is MIDI 59: octave follows the letter
        (66, GB_MAJOR, ("G", -1, 4)),
        (63, C_MAJOR, ("E", -1, 4)),  # Eb (b3) in C
        (61, C_MAJOR, ("C", 1, 4)),  # C# in C
    ],
)
def test_spell(pitch, key, expected):
    assert notation.spell(pitch, key) == expected


def test_key_names():
    assert G_MAJOR.name == "G major"
    assert D_MINOR.name == "D minor"
    assert GB_MAJOR.name == "Gb major"


def scale_notes(pitches, beat_len=U):
    return [GridNote(p, i * beat_len, (i + 1) * beat_len) for i, p in enumerate(pitches)]


def test_detect_key_major_and_minor():
    g_major = scale_notes([67, 69, 71, 72, 74, 76, 78, 79, 74, 71, 67, 67])
    assert notation.detect_key(g_major) == G_MAJOR
    a_minor = scale_notes([57, 60, 64, 69, 64, 60, 57, 59, 60, 62, 64, 68, 69, 57, 64, 69])
    key = notation.detect_key(a_minor)
    assert (key.tonic, key.mode, key.fifths) == (9, "minor", 0)


@pytest.mark.parametrize(
    "start,length,expected",
    [
        (0, 4, [(0, 4)]),  # quarter on the beat
        (0, 16, [(0, 16)]),  # whole bar
        (0, 5, [(0, 4), (4, 1)]),  # quarter tied to a sixteenth
        (2, 4, [(2, 2), (4, 2)]),  # off-beat quarter: two tied eighths
        (4, 12, [(4, 4), (8, 8)]),  # from beat 2 to the end: quarter + half
        (4, 8, [(4, 4), (8, 4)]),  # half on beat 2 hides beat 3: split
        (8, 8, [(8, 8)]),  # half on beat 3
        (0, 6, [(0, 6)]),  # dotted quarter
        (4, 6, [(4, 4), (8, 2)]),  # dotted quarter across the middle: split
        (12, 8, [(12, 4), (16, 4)]),  # across the bar line
        (1, 2, [(1, 2)]),  # 16th-8th-16th
        (3, 2, [(3, 1), (4, 1)]),  # across a beat
    ],
)
def test_cut_four_four(start, length, expected):
    assert notation.cut(start, length, 4) == expected


def test_cut_three_four():
    assert notation.cut(0, 12, 3) == [(0, 12)]  # dotted half fills the bar
    assert notation.cut(4, 8, 3) == [(4, 8)]  # half on beat 2
    assert notation.cut(8, 8, 3) == [(8, 4), (12, 4)]  # across the bar


def test_cut_pieces_always_fill_the_note():
    for start in range(0, 32):
        for length in range(1, 40):
            pieces = notation.cut(start, length, 4)
            assert sum(n for _, n in pieces) == length
            assert pieces[0][0] == start
            for s, n in pieces:
                assert notation.writable(s % 16, n, 4)


def test_split_hands_by_pitch_and_reach():
    notes = [GridNote(43, 0, 8), GridNote(55, 0, 8), GridNote(59, 0, 8), GridNote(71, 0, 4)]
    right, left = notation.split_hands(notes)
    assert [n.pitch for n in right] == [71]
    assert [n.pitch for n in left] == [43, 55, 59]
    # A right-hand chord wider than a tenth gives its bottom note to the left hand.
    wide = [GridNote(60, 0, 4), GridNote(72, 0, 4), GridNote(79, 0, 4), GridNote(48, 0, 4)]
    right, left = notation.split_hands(wide)
    assert [n.pitch for n in right] == [72, 79]
    assert [n.pitch for n in left] == [48, 60]
    # ...but not when the left hand could not reach it either.
    wider = [GridNote(60, 0, 4), GridNote(72, 0, 4), GridNote(79, 0, 4), GridNote(36, 0, 4)]
    right, left = notation.split_hands(wider)
    assert [n.pitch for n in right] == [60, 72, 79]


def test_hand_events_chords_rests_and_small_gaps():
    notes = [
        GridNote(60, 0, 4),
        GridNote(64, 0, 4),
        GridNote(67, 5, 8),  # one-sixteenth gap after the chord: closed
        GridNote(69, 12, 14),  # quarter gap: a rest
    ]
    events = notation.hand_events(notes, 16, keep="top")
    assert events == [
        Event(0, 5, (60, 64)),
        Event(5, 3, (67,)),
        Event(8, 4, ()),
        Event(12, 2, (69,)),
        Event(14, 2, ()),
    ]


def test_hand_events_keeps_melody_or_bass_in_big_chords():
    chord = [GridNote(p, 0, 4) for p in (60, 62, 64, 65, 67, 69)]
    assert notation.hand_events(chord, 4, keep="top")[0].pitches == (64, 65, 67, 69)
    assert notation.hand_events(chord, 4, keep="bottom")[0].pitches == (60, 62, 64, 65)


def test_bar_phase_prefers_bass_and_first_bass_note():
    # Bass notes every 4 beats starting on beat 1 of the grid; melody on every beat.
    notes = [GridNote(43, b * U, (b + 2) * U) for b in range(1, 17, 4)]
    notes += [GridNote(72, b * U, (b + 1) * U) for b in range(0, 17)]
    assert notation.bar_phase(notes, 4) == 1


def test_normalize_beats_halves_fast_and_doubles_slow():
    fast = np.arange(0, 20, 0.3)  # 200 BPM
    notes = [Note(60, t, t + 0.3) for t in np.arange(0.3, 20, 0.6)]  # notes on the odd beats
    beats = notation.normalize_beats(fast, notes)
    assert 60 / np.median(np.diff(beats)) == pytest.approx(100, rel=0.01)
    assert beats[0] == pytest.approx(0.3)
    slow = np.arange(0, 20, 1.5)  # 40 BPM
    assert 60 / np.median(np.diff(notation.normalize_beats(slow, []))) == pytest.approx(80, rel=0.01)


def melody_in_seconds(bpm=90.0, lead=1.3):
    """Four bars of G major in 4/4: quarter-note melody over half-note bass."""
    beat = 60 / bpm
    melody = [71, 71, 72, 74, 74, 72, 71, 69, 67, 67, 69, 71, 71, 69, 69, 69]
    notes = [Note(p, lead + i * beat, lead + (i + 1) * beat - 0.04) for i, p in enumerate(melody)]
    bass = [43, 43, 48, 43, 43, 50, 43, 50]
    notes += [Note(p, lead + i * 2 * beat, lead + (i + 1) * 2 * beat - 0.05) for i, p in enumerate(bass)]
    beats = lead + beat * np.arange(-2, 20)
    return notes, beats


def test_arrange_reproduces_a_simple_piece():
    notes, beats = melody_in_seconds()
    sheet = notation.arrange(notes, beats, title="Test")
    assert sheet.bpm == 90
    assert sheet.key == G_MAJOR
    assert sheet.bars == 4
    assert [e.pitches[0] for e in sheet.right if not e.is_rest] == [71, 71, 72, 74, 74, 72, 71, 69, 67, 67, 69, 71, 71, 69, 69, 69]
    assert all(e.length == U for e in sheet.right)
    assert [(e.start, e.length, e.pitches) for e in sheet.left[:2]] == [(0, 8, (43,)), (8, 8, (43,))]


def test_arrange_without_beats_uses_a_steady_grid():
    notes, _ = melody_in_seconds(bpm=100)
    sheet = notation.arrange(notes, None, title="Test")
    assert sheet.bars >= 4
    assert sheet.right and sheet.left


def test_arrange_rejects_silence():
    with pytest.raises(ValueError, match="no notes"):
        notation.arrange([], None, title="x")


def test_musicxml_round_trip(tmp_path):
    from music21 import converter

    notes, beats = melody_in_seconds()
    notes.append(Note(70, notes[3].start, notes[3].end))  # a Bb against the D: needs a flat
    sheet = notation.arrange(notes, beats, title="Şarkı", subtitle="Piano cover")
    path = tmp_path / "sheet.musicxml"
    notation.write_musicxml(sheet, path)
    text = path.read_text()
    assert "<movement-title>Şarkı</movement-title>" in text
    assert "<fifths>1</fifths>" in text
    assert "<staves>2</staves>" in text
    score = converter.parse(str(path))
    pitches = [p.nameWithOctave for p in score.flatten().pitches]
    assert "B-4" in pitches and "G2" in pitches
    assert len(score.parts[0].getElementsByClass("Measure")) == 4


def waltz(bars=12):
    """Oom-pah-pah: a deep bass note on beat 1, chords on beats 2 and 3, a long melody note per bar."""
    notes = []
    for bar in range(bars):
        start = bar * 3 * U
        root = [36, 43, 41, 43][bar % 4]
        notes.append(GridNote(root, start, start + U))
        for beat in (1, 2):
            notes += [GridNote(p, start + beat * U, start + (beat + 1) * U) for p in (root + 16, root + 19, root + 24)]
        notes.append(GridNote(76 - bar % 3, start, start + 3 * U))
    return notes


def four_four(bars=8):
    """A pop-like 4/4: bass on beats 1 and 3, eighth-note chords, melody with a long note on beat 3."""
    notes = []
    for bar in range(bars):
        start = bar * 4 * U
        root = [43, 40, 48, 50][bar % 4]
        notes += [GridNote(root, start, start + 2 * U), GridNote(root, start + 2 * U, start + 4 * U)]
        notes += [GridNote(root + 16, start + k * 2, start + k * 2 + 2) for k in range(8)]
        notes += [GridNote(76, start, start + 6), GridNote(74, start + 6, start + 8), GridNote(72, start + 8, start + 16)]
    return notes


def test_detect_meter():
    assert notation.detect_meter(waltz()) == 3
    assert notation.detect_meter(four_four()) == 4
    # Shifted by an upbeat it is still a waltz.
    assert notation.detect_meter([GridNote(n.pitch, n.start + U, n.end + U) for n in waltz()]) == 3
    # Steady quarter notes with nothing to tell bars apart, or too little music: 4/4.
    assert notation.detect_meter([GridNote(60, b * U, (b + 1) * U) for b in range(48)]) == 4
    assert notation.detect_meter(waltz(bars=4)) == 4


def test_arrange_finds_waltz_time_and_its_bar_lines():
    beat = 0.45
    upbeat = [Note(72, 0.0, beat * 0.9)]  # one melody note before the first bar
    played = upbeat + [Note(n.pitch, beat * (1 + n.start / U), beat * (1 + n.end / U) - 0.02) for n in waltz()]
    sheet = notation.arrange(played, [i * beat for i in range(-1, 40)], title="Waltz")
    assert sheet.beats_per_bar == 3
    # The upbeat is the last beat of the first bar; every later bar starts with the bass note.
    assert (sheet.right[0].is_rest, sheet.right[0].length, sheet.right[1].pitches) == (True, 2 * U, (72,))
    bass_starts = [e.start for e in sheet.left if e.pitches and min(e.pitches) < 45]
    assert all(start % (3 * U) == 0 for start in bass_starts)
    assert notation.arrange(played, [i * beat for i in range(-1, 40)], title="x", beats_per_bar=4).beats_per_bar == 4


def test_arrange_keeps_four_four():
    beat = 0.5
    played = [Note(n.pitch, beat * n.start / U, beat * n.end / U - 0.02) for n in four_four()]
    assert notation.arrange(played, [i * beat for i in range(40)], title="x").beats_per_bar == 4
