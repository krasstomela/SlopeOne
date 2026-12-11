import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nota import config
from nota.jobs import JobStore, Worker
from nota.server import create_app

FAKE = Path(__file__).with_name("fake_pipeline.py")


@pytest.fixture
def app(tmp_path):
    settings = config.load({"DATA_DIR": str(tmp_path), "MAX_UPLOAD_MB": "1"})
    store = JobStore(settings.jobs_dir)
    worker = Worker(store, settings, command=lambda folder: [sys.executable, str(FAKE), str(folder)])
    app = create_app(settings, worker=worker)
    with TestClient(app) as client:
        yield client


def wait(client, job_id, statuses=("done", "failed"), timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in statuses:
            return job
        time.sleep(0.1)
    raise AssertionError(f"job stuck: {job}")


def upload(client, title="", mode="transcribe", data=b"RIFF....WAVE", name="song.wav", content_type="audio/wav"):
    return client.post(
        "/api/jobs",
        data={"mode": mode, "title": title, "lang": "tr"},
        files={"file": (name, data, content_type)},
    )


def test_page_and_health(app):
    assert app.get("/api/health").json() == {"ok": True}
    page = app.get("/")
    assert page.status_code == 200 and "<title>Nota</title>" in page.text
    assert app.get("/strings/tr.json").json()["appName"] == "Nota"
    assert app.get("/api/config").json()["maxUploadMb"] == 1


def test_upload_runs_to_done_and_serves_files(app, tmp_path):
    res = upload(app)
    assert res.status_code == 201
    job = res.json()
    assert job["status"] == "queued" and job["source"] == "file" and job["upload"] == "upload.wav"
    assert (tmp_path / "jobs" / job["id"] / "upload.wav").read_bytes() == b"RIFF....WAVE"
    done = wait(app, job["id"])
    assert done["status"] == "done"
    assert (done["pages"], done["key"], done["bpm"], done["title"]) == (2, "G major", 96, "From file")
    assert done["stage"] is None and done["finished"]
    pdf = app.get(f"/api/jobs/{job['id']}/pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.headers["content-disposition"] == "inline; filename*=UTF-8''From%20file.pdf"
    assert app.get(f"/api/jobs/{job['id']}/midi").headers["content-disposition"].startswith("attachment;")
    assert app.get(f"/api/jobs/{job['id']}/musicxml").status_code == 200
    assert done["audio"] is True and done["meter"] is None
    sound = app.get(f"/api/jobs/{job['id']}/audio")
    assert sound.status_code == 200 and sound.headers["content-type"] == "audio/mp4"
    assert sound.headers["content-disposition"].startswith("inline;")
    part = app.get(f"/api/jobs/{job['id']}/audio", headers={"Range": "bytes=0-99"})  # what iPhone players ask for
    assert part.status_code == 206 and len(part.content) == 100
    assert app.get(f"/api/jobs/{job['id']}/log").status_code == 404
    listed = app.get("/api/jobs").json()
    assert [j["id"] for j in listed["jobs"]] == [job["id"]] and listed["now"] > 0


def test_link_job(app):
    res = app.post("/api/jobs", data={"mode": "cover", "url": "https://www.youtube.com/watch?v=abc", "style": "30", "meter": "3"})
    assert res.status_code == 201
    job = res.json()
    assert (job["source"], job["url"], job["style"], job["lang"], job["meter"]) == ("url", "https://www.youtube.com/watch?v=abc", 21, "en", 3)
    wait(app, job["id"])


@pytest.mark.parametrize(
    "data,files,error",
    [
        ({"mode": "dance", "url": "https://x.y/z"}, None, "bad_mode"),
        ({"mode": "cover"}, None, "url_or_file"),
        ({"mode": "cover", "url": "javascript:alert(1)"}, None, "bad_url"),
        ({"mode": "cover", "url": "https://x.y/z", "meter": "5"}, None, "bad_meter"),
        ({"mode": "cover", "url": "https://x.y/z", "meter": "2"}, None, "bad_meter"),
        ({"mode": "cover", "url": "https://x.y/z"}, {"file": ("a.wav", b"x", "audio/wav")}, "url_or_file"),
        ({"mode": "cover"}, {"file": ("a.pdf", b"x", "application/pdf")}, "not_audio"),
    ],
)
def test_bad_requests(app, data, files, error):
    res = app.post("/api/jobs", data=data, files=files)
    assert res.status_code == 400
    assert res.json() == {"error": error}
    assert app.get("/api/jobs").json()["jobs"] == []


def test_upload_too_big(app):
    res = upload(app, data=b"x" * (1024 * 1024 + 1))
    assert res.status_code == 413 and res.json() == {"error": "too_big"}
    assert app.get("/api/jobs").json()["jobs"] == []


def test_failure_is_reported_and_retry_runs_again(app, tmp_path):
    job = upload(app, title="fail").json()
    failed = wait(app, job["id"])
    assert (failed["status"], failed["error"], failed["detail"]) == ("failed", "too_long", "900")
    assert app.get(f"/api/jobs/{job['id']}/pdf").status_code == 404
    again = app.post(f"/api/jobs/{job['id']}/retry")
    assert again.status_code == 200 and again.json()["status"] == "queued"
    assert wait(app, job["id"])["status"] == "failed"
    assert app.post(f"/api/jobs/{upload(app).json()['id']}/retry").status_code in (409, 200)


def test_crash_keeps_the_end_of_the_log(app):
    job = upload(app, title="crash").json()
    failed = wait(app, job["id"])
    assert failed["error"] == "crashed"
    assert "boom" in failed["detail"]


def test_delete_cancels_a_running_job(app, tmp_path):
    job = upload(app, title="slow").json()
    wait(app, job["id"], statuses=("running",))
    assert app.delete(f"/api/jobs/{job['id']}").status_code == 204
    assert app.get(f"/api/jobs/{job['id']}").status_code == 404
    assert not (tmp_path / "jobs" / job["id"]).exists()
    # The worker is free again for the next job.
    other = upload(app).json()
    assert wait(app, other["id"])["status"] == "done"


def test_bad_ids_are_not_paths(app):
    assert app.get("/api/jobs/..%2F..%2Fetc").status_code == 404
    assert app.get("/api/jobs/20261211-161949-zz").status_code == 404
    assert app.delete("/api/jobs/nope").status_code == 404


def test_running_jobs_start_over_after_a_restart(tmp_path):
    store = JobStore(tmp_path / "jobs")
    job = store.create({"mode": "cover", "source": "url", "url": "https://x.y"})
    store.update(job["id"], status="running", stage="cover", progress=0.4)
    store.requeue_interrupted()
    again = store.get(job["id"])
    assert (again["status"], again["stage"], again["progress"]) == ("queued", None, None)


def test_every_mode_is_accepted(app):
    for mode in ("melody", "cover", "transcribe"):
        res = app.post("/api/jobs", data={"mode": mode, "url": "https://www.youtube.com/watch?v=abc"})
        assert res.status_code == 201 and res.json()["mode"] == mode
