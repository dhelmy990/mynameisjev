import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from PIL import Image

from intelligence import benchmark as tuning


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Replace server launches and wall time; exercise the real workload and selection."""
    audio = tmp_path / "benchmark.mp3"
    audio.write_bytes(b"synthetic speech fixture")
    hardware = {"vendor": "Dell Inc.", "product": "Latitude 3420"}
    clock = 0
    swaps = 0
    monkeypatch.setattr(tuning, "_hardware", lambda: hardware)
    monkeypatch.setattr(tuning, "_swap_pages", lambda: swaps)
    monkeypatch.setattr(tuning, "perf_counter", lambda: clock)

    def measure(*, faster=None, wrong=False, swap=False, slow_image=False, cold_delay=0):
        @contextmanager
        def running(root, profile, *, threads, batch_size):
            nonlocal clock, swaps
            assert root == tmp_path and profile == "default"
            candidate = (threads, batch_size) == faster
            seconds = 1 if candidate else 2
            first_transcription_delay = cold_delay if candidate else 0
            clock += 5  # server startup, not part of a warm request
            if candidate and swap:
                swaps += 1

            def transcribe(path):
                nonlocal clock, first_transcription_delay
                assert path == audio
                clock += 1 + first_transcription_delay
                first_transcription_delay = 0
                return "The number is seven!"

            def infer(questions, text, images):
                nonlocal clock
                clock += seconds
                if images:
                    assert len(images) == 1
                    with Image.open(images[0]) as image:
                        assert image.getpixel((0, 0)) == (255, 0, 0)
                    if audio.exists():
                        assert "The number is seven!" in text
                    if candidate and slow_image:
                        clock += 2
                    return {"card": {"number": 7, "color": "red"}}
                if len(questions) == 1:
                    return {"flag": {"choice": "blue", "probabilities": {"red": 0.1, "blue": 0.9}}}
                assert questions["status"]["model"] == "jev"
                assert questions["platform"]["model"] == "llm"
                return {
                    "status": {"choice": "late", "probabilities": {"late": 0.8, "early": 0.2}},
                    "platform": 8 if candidate and wrong else 3,
                }

            yield SimpleNamespace(infer=infer, transcribe=transcribe)

        monkeypatch.setitem(sys.modules, "intelligence.runtime", SimpleNamespace(running=running))
        return tuning.benchmark(tmp_path)

    return measure


def test_no_measured_improvement_leaves_profile_absent(run, tmp_path):
    assert run()["selected"] == "default"
    assert not (tmp_path / "latitude-3420.json").exists()


def test_profile_selection(run, tmp_path):
    target = tmp_path / "latitude-3420.json"
    report = run(faster=(2, 256))
    assert report["selected"] == "latitude-3420"
    assert json.loads(target.read_text()) == {"threads": 2, "batch_size": 256}
    assert target.stat().st_mode & 0o777 == 0o600
    baseline = report["measurements"][0]
    assert baseline["startup_s"] == 5
    assert baseline["cold_s"] == {"text": 2, "mp3_image": 3, "suite": 2}
    assert baseline["p50_s"] == 2
    assert baseline["p95_s"] == 3
    assert baseline["jobs_per_s"] == pytest.approx(3 / 7)
    assert baseline["accuracy"] == 1
    assert baseline["peak_rss_kib"] > 0


def test_regression(run, tmp_path):
    report = run(faster=(4, 256), wrong=True)
    assert report["selected"] == "default"
    assert min(row["accuracy"] for row in report["measurements"]) == 0.75
    assert not (tmp_path / "latitude-3420.json").exists()


def test_slower_cold_media_is_not_offset_by_faster_text_and_suite(run, tmp_path):
    report = run(faster=(2, 512), cold_delay=2)
    candidate = report["measurements"][1]
    assert candidate["cold_s"] == {"text": 1, "mp3_image": 4, "suite": 1}
    assert candidate["jobs_per_s"] > report["measurements"][0]["jobs_per_s"]
    assert report["selected"] == "default"
    assert not (tmp_path / "latitude-3420.json").exists()


@pytest.mark.parametrize("problem", ["swap", "slow_image", "other_host", "missing_audio"])
def test_unsafe_measurement_preserves_previous_profile(problem, run, tmp_path, monkeypatch):
    if problem == "other_host":
        monkeypatch.setattr(tuning, "_hardware", lambda: {"vendor": "Dell Inc.", "product": "Other"})
    if problem == "missing_audio":
        (tmp_path / "benchmark.mp3").unlink()
    target = tmp_path / "latitude-3420.json"
    previous = '{"threads":4,"batch_size":256}'
    target.write_text(previous)
    report = run(faster=(2, 512), swap=problem == "swap", slow_image=problem == "slow_image")
    assert report["selected"] == "default"
    assert target.read_text() == previous
