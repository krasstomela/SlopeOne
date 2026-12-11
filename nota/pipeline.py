"""One job, start to finish, in its own process:

    python -m nota.pipeline <job folder>

Reads the job's `job.json` (written by the server), writes the results into
the same folder and reports progress as one JSON object per line on stdout,
which the server's worker reads:

    {"stage": "cover", "progress": 0.4}
    {"title": "...", "duration": 212.3}
    {"done": true, "pages": 6, "key": "G major", "bpm": 96, "audio": true}
    {"error": "too_long", "detail": "..."}

Running in a separate process keeps the models' memory out of the server
and lets a job be cancelled by ending the process.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

from . import config
from .fetch import FetchError

# Output files, as the server lists them for download.
PDF = "sheet.pdf"
MUSICXML = "sheet.musicxml"
MIDI = "performance.mid"
BEATS = "beats.json"
AUDIO = "sheet.m4a"

# Seconds of work per second of audio on a 4-core laptop CPU, for the progress bar.
ESTIMATE = {"transcribe": 0.8, "cover": 0.6, "melody": 0.25}

SUBTITLES = {
    "en": {"melody": "Melody and chords", "cover": "Piano cover", "transcribe": "Piano transcription"},
    "tr": {"melody": "Melodi ve akorlar", "cover": "Piyano cover", "transcribe": "Piyano transkripsiyonu"},
}


def emit(**fields) -> None:
    print(json.dumps(fields, ensure_ascii=False), flush=True)


def run(folder: Path) -> None:
    from . import audio, fetch, melody, models, notation, render, separate

    settings = config.load()
    job = json.loads((folder / "job.json").read_text())
    max_seconds = settings.max_minutes * 60
    mode = job["mode"]
    title = job.get("title") or ""

    if job["source"] == "url":
        emit(stage="download", progress=0)
        source, found_title = fetch.download(job["url"], folder, max_seconds, lambda f: emit(progress=round(f, 3)))
        title = title or found_title
    else:
        source = folder / job["upload"]
        title = title or Path(job.get("filename") or "").stem
    title = render.printable(title) or "Untitled"

    emit(stage="decode", progress=None, title=title)
    wav = folder / "audio.wav"
    seconds = fetch.to_wav(source, wav, max_seconds)
    emit(duration=round(seconds, 1))

    subtitle = SUBTITLES.get(job.get("lang"), SUBTITLES["en"])[mode]
    if mode == "melody":
        emit(stage="separate", progress=0)
        voice, rest, rate = separate.split(wav, settings.cache_dir, lambda f: emit(progress=round(f, 3)))
        emit(stage="melody", progress=None, estimate=round(seconds * ESTIMATE[mode]))
        tune = melody.sung_notes(voice, rate)
        chroma, times = melody.accompaniment_chroma(rest, rate)
        del voice, rest
        notes = tune
    else:
        emit(stage=mode, progress=0 if mode == "cover" else None, estimate=round(seconds * ESTIMATE[mode]))
        if mode == "cover":
            notes = models.cover(wav, folder / MIDI, job.get("style", 1), lambda f: emit(progress=round(f, 3)))
        else:
            notes = models.transcribe(wav, folder / MIDI)

    emit(stage="sheet", progress=None, estimate=None)
    beats = models.detect_beats(wav)
    (folder / BEATS).write_text(json.dumps(beats))
    if mode == "melody":
        sheet = melody.lead_sheet(tune, chroma, times, beats, title=title, subtitle=subtitle)
        audio.write_midi(sheet, folder / MIDI)
    else:
        sheet = notation.arrange(notes, beats, title=title, subtitle=subtitle, beats_per_bar=job.get("meter"))
    notation.write_musicxml(sheet, folder / MUSICXML)

    emit(stage="pdf")
    pages = render.musicxml_to_pdf(folder / MUSICXML, folder / PDF, settings.cache_dir)

    emit(stage="audio")
    try:
        playable = audio.render(sheet, folder / AUDIO)
    except Exception:  # noqa: BLE001 - the sheet is done; only the player is missing
        traceback.print_exc()
        playable = False
    if not playable:
        print("no audio: install fluidsynth and fluid-soundfont-gm", file=sys.stderr)

    for leftover in [wav, source]:
        leftover.unlink(missing_ok=True)
    emit(done=True, pages=pages, key=sheet.key.name, bpm=sheet.bpm, bars=sheet.bars, notes=len(notes), audio=playable)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m nota.pipeline <job folder>", file=sys.stderr)
        return 2
    started = time.time()
    try:
        run(Path(argv[0]))
    except FetchError as err:
        emit(error=err.code, detail=str(err) if str(err) != err.code else "")
    except ValueError as err:
        if "no notes" in str(err):
            emit(error="no_notes")
        elif "no voice" in str(err):
            emit(error="no_voice")
        else:
            traceback.print_exc()
            emit(error="failed", detail=str(err)[:300])
    except Exception as err:  # noqa: BLE001 - every failure is reported to the job
        traceback.print_exc()
        emit(error="failed", detail=f"{type(err).__name__}: {err}"[:300])
    print(f"job finished in {time.time() - started:.0f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
