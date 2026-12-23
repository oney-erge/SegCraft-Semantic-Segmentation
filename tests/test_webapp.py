import io
import time
import zipfile

import numpy as np
import pytest
from conftest import draw_scene
from PIL import Image

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from segcraft import webapp  # noqa: E402
from segcraft.errors import InputError  # noqa: E402


@pytest.fixture
def client(tmp_path):
    return TestClient(webapp.create_app(tmp_path), base_url="http://127.0.0.1:8000")


@pytest.fixture
def own_model(tiny_model, tmp_path, client):
    """A model trained on this computer, as the page offers it."""
    tiny_model().save(tmp_path / "nuts" / "model.pt")
    return next(entry["name"] for entry in client.get("/api/models").json() if entry.get("yours"))


def picture(seed=1):
    content = io.BytesIO()
    Image.fromarray(draw_scene(seed)[0]).save(content, "PNG")
    return content.getvalue()


def wait(client, job_id, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in {"queued", "running", "canceling"}:
            return job
        time.sleep(0.05)
    raise AssertionError("the job did not end")


def test_pictures_go_in_and_results_come_out(client, own_model):
    uploads = [("uploads", (f"photo {index}.png", picture(index), "image/png")) for index in range(2)]
    job_id = client.post("/api/jobs", files=uploads, data={"model": own_model}).json()["id"]
    job = wait(client, job_id)
    assert job["status"] == "completed", job.get("error")
    assert job["title"] == "2 pictures" and job["inputs"] == ["photo 0.png", "photo 1.png"]
    assert job["summary"]["classes"][0]["color"].startswith("#")

    mask = client.get(f"/api/jobs/{job_id}/files/masks/photo 0.png?download=true")
    assert "attachment" in mask.headers["content-disposition"]
    assert np.array(Image.open(io.BytesIO(mask.content))).shape == (72, 96)
    assert client.get(f"/api/jobs/{job_id}/inputs/photo 0.png").content == picture(0)
    archive = zipfile.ZipFile(io.BytesIO(client.get(f"/api/jobs/{job_id}/results.zip").content))
    assert set(archive.namelist()) == set(job["files"])

    assert client.get("/api/jobs").json()[0]["id"] == job_id
    assert client.delete(f"/api/jobs/{job_id}").status_code == 200
    assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_a_video_can_be_played_in_the_page(client, own_model, clip):
    upload = {"uploads": ("clip.mp4", clip(seconds=0.5).read_bytes(), "video/mp4")}
    job = wait(client, client.post("/api/jobs", files=upload, data={"model": own_model, "every": 2}).json()["id"])
    assert job["status"] == "completed" and job["summary"]["frames"] == 3
    video = client.get(f"/api/jobs/{job['id']}/files/comparison.mp4", headers={"range": "bytes=0-99"})
    assert video.status_code == 206 and video.headers["content-type"] == "video/mp4"


def test_a_failed_job_explains_itself(client, own_model):
    upload = {"uploads": ("clip.mp4", b"not a video", "video/mp4")}
    job = wait(client, client.post("/api/jobs", files=upload, data={"model": own_model}).json()["id"])
    assert job["status"] == "failed" and job["error"]["code"] == "invalid_input" and "clip.mp4" in job["error"]["message"]


@pytest.mark.parametrize(
    ("files", "data", "message"),
    [
        ([], {}, "Choose pictures or a video"),
        (["a.png"], {"link": "https://example.com/v"}, "Choose pictures or a video"),
        (["a.exe"], {}, "cannot read .exe"),
        (["a.mp4", "b.mp4"], {}, "one video at a time"),
        (["a.png", "A.png"], {}, "same name"),
        (["a.png"], {"every": "often"}, "every: "),
        (["a.png"], {"model": "../../secret.pt"}, "Unknown model"),
        ([], {"link": "--version"}, "https://"),
        ([], {"link": "file:///etc/passwd"}, "https://"),
    ],
)
def test_bad_requests_are_refused_before_a_job_exists(client, tmp_path, files, data, message):
    uploads = [("uploads", (name, picture(), "application/octet-stream")) for name in files]
    response = client.post("/api/jobs", files=uploads or None, data=data)
    assert response.status_code == 400 and message in response.json()["message"]
    assert client.get("/api/jobs").json() == [] and not (tmp_path / "web").exists()


def test_a_second_job_has_to_wait(client):
    client.app.state.jobs.open("running")
    response = client.post("/api/jobs", files={"uploads": ("a.png", picture(), "image/png")})
    assert response.status_code == 409 and response.json()["code"] == "busy"


def test_a_job_can_be_stopped(client):
    job_id = client.app.state.jobs.open("running")
    assert client.post(f"/api/jobs/{job_id}/stop").json() == {"status": "canceling"}
    assert client.post("/api/jobs/abcdef012345/stop").status_code == 404
    assert client.get("/api/jobs/..%2F..%2Fsecret").status_code == 404


def test_uploaded_names_cannot_leave_the_job_folder(client, own_model, tmp_path):
    upload = {"uploads": ("../../../evil.png", picture(), "image/png")}
    job = wait(client, client.post("/api/jobs", files=upload, data={"model": own_model}).json()["id"])
    assert job["inputs"] == ["evil.png"] and not list(tmp_path.parent.glob("evil.png"))


def test_class_names_reach_a_model_that_looks_for_them(client, monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr("segcraft.api.predict", lambda source, **options: seen.update(options) or {"files": {}})
    data = {"model": "any-class", "classes": "background, crack ,, pothole"}
    started = client.post("/api/jobs", files=[("uploads", ("a.png", b"x"))], data=data).json()
    wait(client, started["id"])
    assert seen["model"] == "any-class" and seen["classes"] == ["background", "crack", "pothole"]


def test_the_page_and_its_facts_load(client):
    page = client.get("/")
    assert page.status_code == 200 and "Choose pictures or a video" in page.text
    assert client.get("/health").json()["service"] == "segcraft"
    assert client.get("/api/computer").json()["packages"]["torch"]
    assert client.get("/api/models").json()[0]["name"] == "everyday"


def test_other_websites_cannot_use_the_app(client):
    assert client.post("/api/jobs", headers={"origin": "https://example.com"}).status_code == 403
    assert client.get("/", headers={"host": "attacker.example:8000"}).status_code == 403
    assert client.post("/api/jobs/abcdef012345/stop", headers={"origin": "http://127.0.0.1:8000"}).status_code == 404


def test_on_a_network_the_app_accepts_its_own_address(monkeypatch, tmp_path):
    monkeypatch.setenv("SEGCRAFT_HOST", "0.0.0.0")
    client = TestClient(webapp.create_app(tmp_path), base_url="http://127.0.0.1:8000")
    assert client.get("/health", headers={"host": "gpu-box:8000"}).status_code == 200
    headers = {"host": "gpu-box:8000", "origin": "https://example.com"}
    assert client.post("/api/jobs", headers=headers).status_code == 403


def test_starting_the_server(monkeypatch):
    from segcraft.cli.main import main

    started, opened = [], []
    monkeypatch.delenv("SEGCRAFT_PORT", raising=False)
    monkeypatch.setenv("SEGCRAFT_HOST", "127.0.0.1")
    monkeypatch.setattr(webapp, "port_in_use", lambda host, port: port == 8000)
    monkeypatch.setattr("uvicorn.run", lambda *args, **options: started.append(options["port"]))
    monkeypatch.setattr(webapp.webbrowser, "open", opened.append)
    assert main(["web", "--no-browser"]) == 0
    assert (started, opened) == ([8001], [])
    assert main(["web", "--port", "8000", "--no-browser"]) == 2  # a port that was asked for is not changed silently
    assert started == [8001]


def test_every_port_taken_is_explained(monkeypatch):
    monkeypatch.setattr(webapp, "port_in_use", lambda host, port: True)
    with pytest.raises(InputError, match="8000 to 8010"):
        webapp.choose_port("127.0.0.1", 8000, explicit=False)
