"""Stands in for `python -m nota.pipeline` in the API tests: no models, just
the same progress lines and output files. The job title picks the outcome."""

import json
import sys
import time
from pathlib import Path

folder = Path(sys.argv[1])
job = json.loads((folder / "job.json").read_text())


def emit(**fields):
    print(json.dumps(fields), flush=True)


emit(stage="decode", title=job.get("title") or "From file")
if job.get("title") == "slow":
    time.sleep(30)
if job.get("title") == "fail":
    emit(error="too_long", detail="900")
    sys.exit(0)
if job.get("title") == "crash":
    print("Traceback: boom", file=sys.stderr)
    sys.exit(1)
emit(stage="transcribe", progress=None, estimate=10)
emit(stage="cover", progress=0.5)
(folder / "sheet.pdf").write_bytes(b"%PDF-1.4 fake")
(folder / "sheet.musicxml").write_text("<score-partwise/>")
(folder / "performance.mid").write_bytes(b"MThd")
(folder / "sheet.m4a").write_bytes(b"\0\0\0\x20ftypM4A " + bytes(1000))
emit(done=True, pages=2, key="G major", bpm=96, bars=8, notes=40, audio=True)
