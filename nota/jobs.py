"""Jobs on disk and the worker that runs them one at a time.

Every job is a folder in DATA_DIR/jobs holding `job.json` and, once done,
the files the pipeline wrote. The worker starts `python -m nota.pipeline`
for the oldest queued job and copies what it reports into `job.json`.
One job at a time: the models use every CPU core.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .config import ROOT, Settings

ID_PATTERN = re.compile(r"^[0-9]{8}-[0-9]{6}-[a-z0-9]{4}$")
ACTIVE = ("queued", "running")

# Fields of a job that the pipeline may report.
REPORTED = {"stage", "progress", "estimate", "title", "duration", "pages", "key", "bpm", "bars", "notes", "audio", "detail"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobStore:
    def __init__(self, folder: Path):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def path(self, job_id: str) -> Path:
        if not ID_PATTERN.match(job_id or ""):
            raise KeyError(job_id)
        return self.folder / job_id

    def new_id(self) -> str:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{stamp}-{secrets.token_hex(2)}"

    def create(self, fields: dict) -> dict:
        with self.lock:
            job_id = self.new_id()
            folder = self.path(job_id)
            folder.mkdir(parents=True)
            job = {"id": job_id, "created": now(), "status": "queued", "stage": None, "progress": None, **fields}
            self._write(job)
            return job

    def get(self, job_id: str) -> dict:
        with self.lock:
            try:
                return json.loads((self.path(job_id) / "job.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError) as err:
                raise KeyError(job_id) from err

    def list(self) -> list[dict]:
        with self.lock:
            jobs = []
            for folder in self.folder.iterdir():
                if ID_PATTERN.match(folder.name):
                    try:
                        jobs.append(self.get(folder.name))
                    except KeyError:
                        continue
            return sorted(jobs, key=lambda j: j["id"], reverse=True)

    def update(self, job_id: str, **fields) -> dict:
        with self.lock:
            job = self.get(job_id)
            job.update(fields)
            self._write(job)
            return job

    def delete(self, job_id: str) -> None:
        with self.lock:
            shutil.rmtree(self.path(job_id), ignore_errors=True)

    def next_queued(self) -> dict | None:
        with self.lock:
            queued = [j for j in self.list() if j["status"] == "queued"]
            return min(queued, key=lambda j: j["id"]) if queued else None

    def requeue_interrupted(self) -> None:
        """Jobs that were running when the server stopped start over."""
        with self.lock:
            for job in self.list():
                if job["status"] == "running":
                    self.update(job["id"], status="queued", stage=None, progress=None)

    def _write(self, job: dict) -> None:
        folder = self.path(job["id"])
        tmp = folder / "job.json.tmp"
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1))
        tmp.replace(folder / "job.json")


def pipeline_command(folder: Path) -> list[str]:
    return [sys.executable, "-m", "nota.pipeline", str(folder)]


class Worker(threading.Thread):
    def __init__(self, store: JobStore, settings: Settings, command: Callable[[Path], list[str]] = pipeline_command):
        super().__init__(daemon=True, name="nota-worker")
        self.store = store
        self.settings = settings
        self.command = command
        self.wake = threading.Event()
        self.process: subprocess.Popen | None = None
        self.current: str | None = None
        self.cancelled: set[str] = set()
        self.stopping = False

    @property
    def idle(self) -> bool:
        return self.current is None and self.store.next_queued() is None

    def poke(self) -> None:
        self.wake.set()

    def cancel(self, job_id: str) -> None:
        if self.current == job_id and self.process:
            self.cancelled.add(job_id)
            self.process.kill()

    def stop(self) -> None:
        self.stopping = True
        self.wake.set()

    def run(self) -> None:
        while not self.stopping:
            job = self.store.next_queued()
            if job is None:
                self.wake.wait(timeout=5)
                self.wake.clear()
                continue
            self.run_job(job)

    def env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["DATA_DIR"] = str(self.settings.data_dir)
        env.setdefault("HF_HOME", str(self.settings.cache_dir / "hf"))
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        bin_dir = str(Path(sys.executable).parent)  # yt-dlp finds deno next to python
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        return env

    def run_job(self, job: dict) -> None:
        job_id = job["id"]
        folder = self.store.path(job_id)
        self.current = job_id
        self.store.update(job_id, status="running", started=now(), stage=None, progress=None, error=None, detail=None)
        result: dict = {}
        log = (folder / "log.txt").open("w")
        try:
            self.process = subprocess.Popen(
                self.command(folder), cwd=str(ROOT), env=self.env(), stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1
            )
            for line in self.process.stdout:
                try:
                    report = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if report.get("error"):
                    result = {"status": "failed", "error": report["error"], "detail": report.get("detail") or None}
                elif report.get("done"):
                    result = {"status": "done", **{k: v for k, v in report.items() if k in REPORTED}}
                fields = {k: v for k, v in report.items() if k in REPORTED}
                if "stage" in report:
                    fields["stage_started"] = time.time()
                if fields and job_id not in self.cancelled:
                    try:
                        self.store.update(job_id, **fields)
                    except KeyError:
                        pass  # deleted while running
            self.process.wait()
        except OSError as err:
            result = {"status": "failed", "error": "failed", "detail": str(err)}
        finally:
            log.close()
            self.process = None
            self.current = None
        if job_id in self.cancelled:
            self.cancelled.discard(job_id)
            return  # the server deleted it
        if not result:
            result = {"status": "failed", "error": "crashed", "detail": _tail(folder / "log.txt")}
        try:
            self.store.update(job_id, finished=now(), stage=None, progress=None, estimate=None, **result)
        except KeyError:
            pass  # deleted while running


def _tail(path: Path, lines: int = 3) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").strip().splitlines()[-lines:])[-300:]
    except OSError:
        return ""
