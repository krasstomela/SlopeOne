"""Play the sheet: what the PDF says, as piano sound for the app's player.

The sheet's notes (not the model's raw output) are written to MIDI at the
sheet's tempo, FluidSynth plays them with a General MIDI piano sound font and
ffmpeg makes an AAC file that the iPhone plays in the page.

Needs the `fluidsynth` and `fluid-soundfont-gm` packages; without them there
is simply no player.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from .notation import UNITS_PER_BEAT, Sheet

SOUND_FONTS = [
    Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
    Path("/usr/share/sounds/sf2/default-GM.sf2"),
    Path("/usr/share/soundfonts/default.sf2"),
]
VELOCITY = {"right": 84, "left": 70}  # melody a little above the accompaniment
TAIL = 1.5  # seconds after the last note, for the sound to die away


def sound_font() -> Path | None:
    return next((p for p in SOUND_FONTS if p.exists()), None)


def available() -> bool:
    return bool(shutil.which("fluidsynth") and shutil.which("ffmpeg") and sound_font())


def write_midi(sheet: Sheet, path) -> None:
    import pretty_midi

    unit = 60.0 / sheet.bpm / UNITS_PER_BEAT
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(sheet.bpm))
    piano = pretty_midi.Instrument(program=0, name="Piano")
    end = 0.0
    for hand, events in (("right", sheet.right), ("left", sheet.left)):
        for ev in events:
            for pitch in ev.pitches:
                start, stop = ev.start * unit, ev.end * unit
                piano.notes.append(pretty_midi.Note(VELOCITY[hand], pitch, start, stop))
                end = max(end, stop)
    # A pedal-off event after the end keeps the player going while the last notes ring.
    piano.control_changes.append(pretty_midi.ControlChange(64, 0, end + TAIL))
    pm.instruments.append(piano)
    pm.write(str(path))


def render(sheet: Sheet, out: Path) -> bool:
    """Write the sheet as AAC audio to `out`; False when the tools are missing."""
    if not available():
        return False
    font = sound_font()
    out = Path(out)
    midi = out.with_suffix(".mid.tmp")
    wav = out.with_suffix(".wav.tmp")
    try:
        write_midi(sheet, midi)
        subprocess.run(
            ["fluidsynth", "-ni", "-q", "-g", "0.5", "-r", "44100", "-T", "wav", "-F", str(wav), str(font), str(midi)],
            check=True, capture_output=True, timeout=600,
        )
        subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(wav),
             "-af", f"volume={_gain(wav):.1f}dB", "-c:a", "aac", "-b:a", "128k",
             "-movflags", "+faststart", "-f", "mp4", str(out)],
            check=True, capture_output=True, timeout=600,
        )
    finally:
        midi.unlink(missing_ok=True)
        wav.unlink(missing_ok=True)
    return True


def _gain(wav: Path) -> float:
    """Decibels that bring the loudest moment to 1 dB below full scale."""
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(wav), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, timeout=600,
    )
    found = re.search(r"max_volume: (-?[\d.]+) dB", out.stderr)
    return min(24.0, -1.0 - float(found.group(1))) if found else 0.0
