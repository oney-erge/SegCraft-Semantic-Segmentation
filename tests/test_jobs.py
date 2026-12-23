"""Who wins when a stop, an error, a full disk or a restart meets a running job (see docs/ARCHITECTURE.md)."""

import json

import pytest

from segcraft.errors import Canceled, InputError
from segcraft.jobs import Busy, Jobs


@pytest.fixture
def jobs(tmp_path):
    return Jobs(tmp_path / "web")


def write_result(output, on_progress, should_stop):
    output.mkdir()
    (output / "overlay.mp4").write_bytes(b"video")
    return {"frames": 3}


def test_a_finished_job_offers_its_files(jobs):
    job_id = jobs.open("clip.mp4")
    jobs.run(job_id, write_result)
    job = jobs.get(job_id)
    assert (job["status"], job["summary"], job["files"]) == ("completed", {"frames": 3}, ["overlay.mp4"])
    assert jobs.file(job_id, "overlay.mp4").read_bytes() == b"video"


def test_files_are_not_offered_early_or_after_a_change(jobs):
    job_id = jobs.open("clip.mp4")

    def look_while_running(output, *hooks):
        write_result(output, *hooks)
        assert jobs.get(job_id)["files"] == []
        with pytest.raises(KeyError):
            jobs.file(job_id, "overlay.mp4")
        return {}

    jobs.run(job_id, look_while_running)
    (jobs.folder(job_id) / "output" / "overlay.mp4").write_bytes(b"something else")
    assert jobs.get(job_id)["files"] == []
    with pytest.raises(KeyError):
        jobs.file(job_id, "overlay.mp4")


@pytest.mark.parametrize("name", ["../job.json", "job.json", "/etc/passwd", "..\\job.json"])
def test_only_result_files_can_be_read(jobs, name):
    job_id = jobs.open("clip.mp4")
    jobs.run(job_id, write_result)
    with pytest.raises(KeyError):
        jobs.file(job_id, name)


def test_one_job_runs_at_a_time(jobs):
    first = jobs.open("a")
    with pytest.raises(Busy):
        jobs.open("b")
    jobs.run(first, write_result)
    assert jobs.open("b") != first


def test_a_stop_before_the_end_wins_over_success(jobs):
    job_id = jobs.open("a")

    def stopped_at_the_last_moment(output, *hooks):
        assert jobs.stop(job_id) == "canceling"
        return write_result(output, *hooks)

    jobs.run(job_id, stopped_at_the_last_moment)
    assert jobs.get(job_id)["status"] == "canceled" and "summary" not in jobs.get(job_id)


def test_a_stop_before_the_end_wins_over_an_error(jobs):
    job_id = jobs.open("a")

    def stopped_then_broken(output, *hooks):
        jobs.stop(job_id)
        raise InputError("no frames")

    jobs.run(job_id, stopped_then_broken)
    assert jobs.get(job_id)["status"] == "canceled"


def test_a_stop_before_the_start_prevents_the_work(jobs):
    job_id = jobs.open("a")
    jobs.stop(job_id)
    jobs.run(job_id, lambda *hooks: pytest.fail("the work started"))
    assert jobs.get(job_id)["status"] == "canceled"


def test_a_late_stop_changes_nothing(jobs):
    done, failed = jobs.open("a"), None
    jobs.run(done, write_result)
    assert jobs.stop(done) == "completed"
    failed = jobs.open("b")
    jobs.run(failed, lambda *hooks: 1 / 0)
    assert jobs.stop(failed) == "failed"
    assert "ZeroDivisionError" in jobs.get(failed)["error"]["message"]


def test_the_work_sees_the_stop(jobs):
    job_id = jobs.open("a")

    def polite(output, on_progress, should_stop):
        assert not should_stop()
        jobs.stop(job_id)
        assert should_stop()
        raise Canceled("Stopped.")

    jobs.run(job_id, polite)
    assert jobs.get(job_id)["status"] == "canceled"


def test_a_job_cut_off_by_a_restart_is_interrupted_and_not_repeated(jobs):
    job_id = jobs.open("a")
    jobs._change(job_id, status="running")
    again = Jobs(jobs.root)
    assert again.get(job_id)["status"] == "interrupted" and again.stop(job_id) == "interrupted"
    assert Jobs(jobs.root).get(job_id)["status"] == "interrupted"
    assert again.open("b")


def test_finished_jobs_are_found_after_a_restart(jobs):
    job_id = jobs.open("a")
    jobs.run(job_id, write_result)
    assert Jobs(jobs.root).get(job_id)["files"] == ["overlay.mp4"]


def test_foreign_folders_are_left_alone(tmp_path):
    root = tmp_path / "web"
    for name, content in {"notes": "{}", "abcdef012345": "not json", "abcdef012346": json.dumps({"id": "other"})}.items():
        (root / name).mkdir(parents=True)
        (root / name / "job.json").write_text(content, encoding="utf-8")
    assert Jobs(root).recent() == []
    assert (root / "notes" / "job.json").read_text(encoding="utf-8") == "{}"


def fail_to_save(jobs, monkeypatch, when):
    real = jobs._write

    def write(folder, job):
        if when(job):
            raise OSError("private detail of the disk")
        real(folder, job)

    monkeypatch.setattr(jobs, "_write", write)


def test_a_result_that_cannot_be_saved_is_not_called_completed(jobs, monkeypatch):
    job_id = jobs.open("a")
    fail_to_save(jobs, monkeypatch, lambda job: job["status"] == "completed")
    jobs.run(job_id, write_result)
    assert jobs.get(job_id)["status"] == "failed" and jobs.get(job_id)["files"] == []


@pytest.mark.parametrize("asked_to_stop", [True, False])
def test_an_end_that_cannot_be_saved_is_still_shown(jobs, monkeypatch, asked_to_stop):
    job_id = jobs.open("a")

    def work(output, *hooks):
        if asked_to_stop:
            jobs.stop(job_id)
        fail_to_save(jobs, monkeypatch, lambda job: True)
        raise InputError("no frames")

    jobs.run(job_id, work)
    job = jobs.get(job_id)
    assert job["status"] == ("canceled" if asked_to_stop else "failed")
    assert "could not be saved" in job["error"]["message"] and "private detail" not in job["error"]["message"]
    assert Jobs(jobs.root).get(job_id)["status"] == "interrupted"  # the disk never learned how it ended


def test_progress_is_visible_but_not_written(jobs):
    job_id = jobs.open("a")

    def work(output, on_progress, should_stop):
        on_progress({"stage": "predicting", "done": 1})
        assert jobs.get(job_id)["progress"]["done"] == 1
        assert "predicting" not in (jobs.folder(job_id) / "job.json").read_text(encoding="utf-8")
        return {}

    jobs.run(job_id, work)
    assert jobs.get(job_id)["progress"] is None


def test_deleting_removes_the_files_of_ended_jobs_only(jobs, monkeypatch):
    job_id = jobs.open("a")
    with pytest.raises(Busy):
        jobs.delete(job_id)
    jobs.run(job_id, write_result)
    with monkeypatch.context() as patch:
        patch.setattr("shutil.rmtree", lambda folder: (_ for _ in ()).throw(PermissionError("in use")))
        with pytest.raises(Busy, match="open in another program"):
            jobs.delete(job_id)
    jobs.delete(job_id)
    assert not jobs.folder(job_id).exists() and jobs.recent() == []
    with pytest.raises(KeyError):
        jobs.delete("../../etc")
