"""The web server: the app's page from web/, and /api for jobs.

    python -m nota.server

Listens on HOST:PORT (127.0.0.1:8788); `tailscale serve` puts HTTPS in front.
With AUTO_UPDATE=1 it runs deploy/update.sh every 15 minutes and exits when
the code changed (systemd starts it again), waiting for a running job first.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, pipeline
from .fetch import FetchError, check_url
from .jobs import JobStore, Worker

log = logging.getLogger("nota")

WEB = config.ROOT / "web"
MODES = ("melody", "cover", "transcribe")
LANGS = ("en", "tr")
AUDIO_TYPES = re.compile(r"^(audio|video)/")
DOWNLOADS = {
    "pdf": (pipeline.PDF, "application/pdf", "inline"),
    "musicxml": (pipeline.MUSICXML, "application/vnd.recordare.musicxml+xml", "attachment"),
    "midi": (pipeline.MIDI, "audio/midi", "attachment"),
    "audio": (pipeline.AUDIO, "audio/mp4", "inline"),
}
UPDATE_EVERY = 15 * 60


def create_app(settings: config.Settings | None = None, start_worker: bool = True, worker: Worker | None = None) -> FastAPI:
    settings = settings or config.load()
    store = JobStore(settings.jobs_dir)
    worker = worker or Worker(store, settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_worker:
            store.requeue_interrupted()
            worker.start()
            if settings.auto_update:
                threading.Thread(target=auto_update, args=(worker,), daemon=True, name="nota-update").start()
        yield
        worker.stop()

    app = FastAPI(title="Nota", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = store
    app.state.worker = worker
    app.state.settings = settings

    def find(job_id: str) -> dict:
        try:
            return store.get(job_id)
        except KeyError:
            raise HTTPException(404, "not_found") from None

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/api/config")
    def app_config():
        return {"maxMinutes": settings.max_minutes, "maxUploadMb": settings.max_upload_mb, "styles": 21}

    @app.get("/api/jobs")
    def list_jobs():
        return {"jobs": store.list(), "now": time.time()}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        return find(job_id)

    @app.post("/api/jobs", status_code=201)
    def create_job(
        mode: str = Form(...),
        url: str = Form(""),
        file: UploadFile | None = File(None),
        title: str = Form(""),
        style: int = Form(1),
        meter: int = Form(0),
        lang: str = Form("en"),
    ):
        if mode not in MODES:
            raise HTTPException(400, "bad_mode")
        if meter not in (0, 3, 4):  # 0: found from the music
            raise HTTPException(400, "bad_meter")
        has_file = file is not None and bool(file.filename)
        if has_file == bool(url.strip()):
            raise HTTPException(400, "url_or_file")
        fields = {
            "mode": mode,
            "title": title.strip()[:200],
            "style": min(max(style, 1), 21),
            "meter": meter or None,
            "lang": lang if lang in LANGS else "en",
        }
        if has_file:
            if file.content_type and not AUDIO_TYPES.match(file.content_type) and file.content_type != "application/octet-stream":
                raise HTTPException(400, "not_audio")
            suffix = Path(file.filename).suffix.lower()
            suffix = suffix if re.fullmatch(r"\.[a-z0-9]{1,5}", suffix) else ""
            fields.update(source="file", filename=Path(file.filename).name[:200], upload=f"upload{suffix}")
        else:
            try:
                fields.update(source="url", url=check_url(url))
            except FetchError as err:
                raise HTTPException(400, err.code) from None
        job = store.create(fields)
        if has_file:
            limit = settings.max_upload_mb * 1024 * 1024
            size = 0
            target = store.path(job["id"]) / fields["upload"]
            with target.open("wb") as out:
                while chunk := file.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        out.close()
                        store.delete(job["id"])
                        raise HTTPException(413, "too_big")
                    out.write(chunk)
        worker.poke()
        return job

    @app.delete("/api/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str):
        find(job_id)
        worker.cancel(job_id)
        store.delete(job_id)

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str):
        job = find(job_id)
        if job["status"] != "failed":
            raise HTTPException(409, "not_failed")
        folder = store.path(job_id)
        if job["source"] == "file" and not (folder / job["upload"]).exists():
            raise HTTPException(409, "upload_gone")
        job = store.update(job_id, status="queued", error=None, detail=None, stage=None, progress=None)
        worker.poke()
        return job

    @app.get("/api/jobs/{job_id}/{kind}")
    def download(job_id: str, kind: str):
        job = find(job_id)
        if kind not in DOWNLOADS or job["status"] != "done":
            raise HTTPException(404, "not_found")
        name, media_type, disposition = DOWNLOADS[kind]
        path = store.path(job_id) / name
        if not path.exists():
            raise HTTPException(404, "not_found")
        stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", job.get("title") or "sheet").strip()[:120] or "sheet"
        filename = f"{stem}{Path(name).suffix}"
        headers = {"Content-Disposition": f"{disposition}; filename*=UTF-8''{quote(filename)}", "Cache-Control": "no-cache"}
        return FileResponse(path, media_type=media_type, headers=headers)

    @app.exception_handler(HTTPException)
    def http_error(request, exc: HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


def auto_update(worker: Worker) -> None:
    """Pull new commits every 15 minutes; restart when the code changed."""
    script = config.ROOT / "deploy" / "update.sh"
    while True:
        time.sleep(UPDATE_EVERY)
        try:
            out = subprocess.run(["bash", str(script)], cwd=config.ROOT, capture_output=True, text=True, timeout=1800)
        except (OSError, subprocess.TimeoutExpired) as err:
            log.warning("auto update failed: %s", err)
            continue
        if out.returncode != 0:
            log.warning("auto update failed: %s", out.stderr.strip()[-500:])
            continue
        if "restart" in out.stdout.split():
            log.warning("code changed, restarting when idle")
            while not worker.idle:
                time.sleep(10)
            os._exit(0)


def main() -> None:
    import uvicorn

    settings = config.load()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    log.info("nota listening on http://%s:%s, data in %s", settings.host, settings.port, settings.data_dir)
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="warning", proxy_headers=True)


if __name__ == "__main__":
    main()
