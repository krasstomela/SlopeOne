"""Getting the audio: a link (YouTube or any site yt-dlp knows) or an uploaded
file, decoded to one 44.1 kHz WAV file that every later step reads."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

SAMPLE_RATE = 44100


class FetchError(Exception):
    """A problem the user can fix (bad link, too long, not audio)."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code)
        self.code = code


def check_url(url: str) -> str:
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise FetchError("bad_url")
    return url


def download(url: str, folder: Path, max_seconds: float, progress: Callable[[float], None] = lambda f: None) -> tuple[Path, str]:
    """Download the best audio of a link into `folder`. Returns (file, title)."""
    import yt_dlp

    def hook(d):
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if total:
                progress(min(1.0, d.get("downloaded_bytes", 0) / total))

    options = {
        "format": "bestaudio/best",
        "outtmpl": str(folder / "source.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [hook],
        "max_filesize": 500 * 1024 * 1024,
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)
            if info.get("_type") == "playlist":
                raise FetchError("playlist")
            duration = info.get("duration")
            if duration and duration > max_seconds:
                raise FetchError("too_long", str(int(duration)))
            info = ydl.process_ie_result(info, download=True)
            path = Path(ydl.prepare_filename(info))
    except yt_dlp.utils.DownloadError as err:
        raise FetchError("download_failed", str(err).replace("ERROR: ", "")[:300]) from err
    if not path.exists():
        matches = sorted(folder.glob("source.*"))
        if not matches:
            raise FetchError("download_failed")
        path = matches[0]
    return path, (info.get("title") or "").strip()


def duration_of(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    try:
        return float(json.loads(out.stdout)["format"]["duration"])
    except (KeyError, ValueError, json.JSONDecodeError) as err:
        raise FetchError("not_audio") from err


def to_wav(source: Path, out: Path, max_seconds: float) -> float:
    """Decode any audio or video file to a stereo 44.1 kHz WAV. Returns seconds."""
    seconds = duration_of(source)
    if seconds > max_seconds:
        raise FetchError("too_long", str(int(seconds)))
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(source), "-vn", "-ac", "2", "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", str(out)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0 or not out.exists():
        raise FetchError("not_audio", result.stderr[-300:])
    return seconds
