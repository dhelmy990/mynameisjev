import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
from openjev.backends.llamacpp import LlamaBackend
from openjev.config import Settings
from openjev.errors import APIError
from PIL import Image

from intelligence import inference, runtime
from intelligence.inference import Engine


JEV = {
    "model": "jev",
    "instructions": ["app rules", "suite rules", "classify overtime"],
    "choices": {"yes": "Reported", "unknown": "Not stated"},
}
TIME = {
    "model": "llm",
    "instructions": ["app rules", "suite rules", "extract time"],
    "schema": {"type": ["string", "null"], "pattern": "^([01][0-9]|2[0-3]):[0-5][0-9]$"},
}


@pytest.fixture
def model(tmp_path):
    # Keep OpenJev's real prompt compiler, tokenizer calls and post-sampling readout.
    requests = []
    replies = {
        "/completion": {
            "completion_probabilities": [{"top_probs": [{"id": 32, "prob": 0.1}, {"id": 33, "prob": 0.9}]}],
            "timings": {"cache_n": 0, "prompt_ms": 10, "predicted_ms": 1},
            "tokens_evaluated": 10, "tokens_predicted": 1, "truncated": False,
        },
        "/v1/chat/completions": {
            "choices": [{"message": {"content": '"07:43"'}, "finish_reason": "stop"}]
        },
    }

    def respond(request):
        path = request.url.path
        payload = json.loads(request.content)
        if path == "/apply-template":
            return httpx.Response(200, json={"prompt": "\n".join(m["content"] for m in payload["messages"])})
        if path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        requests.append(payload)
        return httpx.Response(200, json=replies[path])

    with asyncio.Runner() as runner:
        backend = LlamaBackend(Settings(_env_file=None, template_cache=False))
        runner.run(backend.close())
        backend.client = httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(respond))
        backend.labels = [("A", 32), ("B", 33)]
        backend.vision = True
        try:
            yield Engine(tmp_path, 4, backend, runner), requests, replies
        finally:
            runner.run(backend.close())


def test_field_ranking_reuses_only_unchanged_guide(model):
    engine, requests, _ = model
    for text, question in [('first observation', JEV), ('second observation', JEV),
                           ('third observation', {**JEV, 'instructions': ['revised guide']})]:
        result = engine.infer({'answer': question}, text, [], guide_first=True)
        assert result['answer']['choice'] == 'unknown'
    primes = [r['prompt'] for r in requests if r.get('n_predict') == 0]
    assert len(primes) == 2 and 'revised guide' in primes[1]
    assert all('observation' not in prefix for prefix in primes)
    reads = [r['prompt'] for r in requests if r.get('n_predict') == 1]
    assert reads[1].startswith(primes[0]) and reads[2].startswith(primes[1])
    assert 'second observation' in reads[1] and 'first observation' not in reads[1]


@pytest.mark.parametrize("status", [503, 504, 529])
def test_backend_outage_is_safe_and_retryable(model, monkeypatch, status):
    engine, _, _ = model

    async def outage(path, payload):
        raise APIError("private backend detail", status)

    monkeypatch.setattr(engine.backend, "call", outage)
    with pytest.raises(RuntimeError) as failure:
        engine.infer({"start": TIME}, "Monday", [])
    assert failure.value.question == "start"
    assert "private backend detail" not in str(failure.value)


def test_incomplete_distribution(model):
    engine, _, replies = model
    replies["/completion"]["completion_probabilities"][0]["top_probs"].pop()
    with pytest.raises(ValueError) as failure:
        engine.infer({"start": TIME, "overtime": JEV}, "private evidence", [])
    assert failure.value.question == "overtime"
    assert "private evidence" not in str(failure.value)


@pytest.mark.parametrize("output", ['"25:00"', '"07:43" trailing', '[]', 'NaN'])
def test_invalid_schema_result(model, output):
    engine, _, replies = model
    replies["/v1/chat/completions"]["choices"][0]["message"]["content"] = output
    with pytest.raises(ValueError) as failure:
        engine.infer({"start": TIME}, "Monday", [])
    assert failure.value.question == "start"
    assert output not in str(failure.value)


def test_truncated_text_fails_even_if_valid_json(model):
    engine, _, replies = model
    replies["/v1/chat/completions"]["choices"][0]["finish_reason"] = "length"
    with pytest.raises(ValueError) as failure:
        engine.infer({"start": TIME}, "Monday", [])
    assert failure.value.question == "start"


def test_all_questions_receive_same_evidence_without_sibling_context(model, tmp_path):
    engine, requests, replies = model
    paths = [tmp_path / "a", tmp_path / "b"]
    Image.new("RGB", (40, 40), "red").save(paths[0], "PNG")
    Image.new("RGB", (40, 40), "blue").save(paths[1], "WEBP", lossless=True)
    evidence = "Monday attendance\nTranscript: Started at 07:43"
    assert engine.infer({"start": TIME, "overtime": JEV}, evidence, paths) == {
        "start": "07:43",
        "overtime": {"choice": "unknown", "probabilities": {"yes": 0.1, "unknown": 0.9}},
    }
    llm, jev = requests
    system, user = llm["messages"]
    assert system["role"] == "system" and user["role"] == "user"
    assert system["content"].index("app rules") < system["content"].index("suite rules") < system["content"].index("extract time")
    assert "classify overtime" not in system["content"]
    assert llm["response_format"]["json_schema"]["schema"] == TIME["schema"]
    text, *images = user["content"]
    assert text == {"type": "text", "text": evidence}
    prompt = jev["prompt"]["prompt_string"]
    assert prompt.index("app rules") < prompt.index("suite rules") < prompt.index("classify overtime")
    assert "extract time" not in prompt and evidence in prompt
    assert jev["post_sampling_probs"] and jev["n_probs"] == 2
    for encoded in ([part["image_url"]["url"].split(",")[1] for part in images], jev["prompt"]["multimodal_data"]):
        assert [Image.open(io.BytesIO(base64.b64decode(data))).getpixel((0, 0)) for data in encoded] == [
            (255, 0, 0), (0, 0, 255)
        ]

    # The next job must see only its own evidence, even on the same engine.
    replies["/v1/chat/completions"]["choices"][0]["message"]["content"] = "null"
    assert engine.infer({"start": TIME, "overtime": JEV}, "Tuesday", [])["start"] is None
    assert "Monday" not in json.dumps(requests[2:]) and "image_url" not in json.dumps(requests[2:])
    assert isinstance(requests[3]["prompt"], str)


def test_standalone_free_text(model):
    engine, requests, replies = model
    replies["/v1/chat/completions"]["choices"][0]["message"]["content"] = "A short answer"
    question = {"model": "llm", "instructions": ["app rules", "summarize"]}
    assert engine.infer({"summary": question}, "details", []) == {"summary": "A short answer"}
    assert "response_format" not in requests[0]
    instructions = requests[0]["messages"][0]["content"]
    assert instructions.index("app rules") < instructions.index("summarize")


def test_inference_deadline_is_shared_and_reports_the_expiring_question(model, monkeypatch):
    engine, requests, _ = model
    clock = [100.0]
    monkeypatch.setattr(engine.runner.get_loop(), "time", lambda: clock[0])
    call = engine.backend.call

    async def timed_call(path, payload):
        clock[0] += 0.6
        return await call(path, payload)

    monkeypatch.setattr(engine.backend, "call", timed_call)
    with pytest.raises(RuntimeError) as failure:
        engine.infer({"one": TIME, "two": TIME, "three": TIME}, "Monday", [], timeout=1)
    assert failure.value.question == "two"
    assert len(requests) == 2


def test_inference_cancels_inflight_request(model, monkeypatch):
    engine, _, _ = model
    cancelled = []

    async def delayed_call(path, payload):
        try:
            await asyncio.sleep(0.2)
        except asyncio.CancelledError:
            cancelled.append(path)
            raise

    monkeypatch.setattr(engine.backend, "call", delayed_call)
    with pytest.raises(RuntimeError) as failure:
        engine.infer({"start": TIME}, "Monday", [], timeout=0.01)
    assert failure.value.question == "start"
    assert cancelled == ["/v1/chat/completions"]


@pytest.mark.parametrize(("budget", "limits"), [(10, [10, 7]), (2000, [30, 900])])
def test_transcription_shares_remaining_budget_between_processes(model, monkeypatch, budget, limits):
    engine, _, _ = model
    clock = [100.0]
    observed = []

    def run(command, **kwargs):
        observed.append(kwargs["timeout"])
        clock[0] += 3
        return subprocess.CompletedProcess(command, 0, stdout="Transcript")

    monkeypatch.setattr(inference, "monotonic", lambda: clock[0])
    monkeypatch.setattr(subprocess, "run", run)
    assert engine.transcribe(Path("audio.mp3"), timeout=budget) == "Transcript"
    assert observed == limits


def test_transcription_timeout_is_retryable_without_exposing_audio_path(model, monkeypatch):
    engine, _, _ = model

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(RuntimeError) as failure:
        engine.transcribe(Path("private.mp3"), timeout=1)
    assert "private.mp3" not in str(failure.value)


def test_expired_budget_starts_neither_decoder_nor_inference(model, monkeypatch):
    engine, requests, _ = model
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("started expired job"))
    with pytest.raises(RuntimeError):
        engine.transcribe(Path("audio.mp3"), timeout=0)
    with pytest.raises(RuntimeError) as failure:
        engine.infer({"start": TIME}, "Monday", [], timeout=0)
    assert failure.value.question == "start"
    assert not requests


def test_transcription_uses_private_pcm_and_cleans_up(model, tmp_path):
    engine, _, _ = model
    staging = tmp_path / "transcription"
    staging.mkdir(mode=0o755)
    audio = tmp_path / "original.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=0.2", audio], check=True)
    # Substitute just the external model. Inspect the actual ffmpeg output at its boundary.
    cli = tmp_path / "bin" / "whisper-cli"
    cli.parent.mkdir()
    cli.write_text('''#!/usr/bin/env python3
import sys, wave
from pathlib import Path
args = sys.argv
assert "-ng" in args and args[args.index("-l") + 1] == "auto"
source = Path(args[args.index("-f") + 1])
assert source.parent.name.startswith("pcm-")
assert source.parent.parent == Path(args[0]).parents[1] / "transcription"
assert source.parent.stat().st_mode & 0o777 == 0o700
with wave.open(str(source)) as pcm:
    assert (pcm.getnchannels(), pcm.getframerate(), pcm.getsampwidth()) == (1, 16000, 2)
print("Monday attendance")
''')
    cli.chmod(0o700)
    assert engine.transcribe(audio) == "Monday attendance"
    assert staging.stat().st_mode & 0o777 == 0o700
    assert not any(staging.iterdir())
    assert set(tmp_path.iterdir()) == {audio, cli.parent, staging}


def test_doctor_rejects_unverified_models(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "ggml-base.bin").write_bytes(b"wrong")
    assert runtime.doctor(tmp_path) == {
        "ffmpeg": bool(shutil.which("ffmpeg")), "llama-server": False, "whisper-cli": False,
        "Qwen3.5-4B-Q4_K_M.gguf": False, "mmproj-F16.gguf": False, "ggml-base.bin": False,
    }


@pytest.mark.parametrize(("profile", "overrides", "values"), [
    ("default", {}, ("4", "512")),
    ("default", {"threads": 2, "batch_size": 128}, ("2", "128")),
    ("latitude-3420", {}, ("2", "256")),
])
def test_runtime_private_cpu_server_and_profiles(tmp_path, monkeypatch, profile, overrides, values):
    (tmp_path / "latitude-3420.json").write_text('{"threads":2,"batch_size":256}')
    monkeypatch.setattr(runtime, "doctor", lambda root: {"ffmpeg": True})
    monkeypatch.setenv("INTELLIGENCE_ADMIN_KEY", "not-for-child-processes")
    launched = []

    class Process:
        stopped = False

        def __init__(self, command, **kwargs):
            self.args = command
            self.env = kwargs.get("env", os.environ)
            launched.append(self)

        def poll(self):
            return 0 if self.stopped else None

        def terminate(self):
            self.stopped = True

        def wait(self, timeout=None):
            assert self.stopped
            return 0

    async def ready(backend):
        return True

    async def initialize(backend):
        backend.vision = True

    monkeypatch.setattr(subprocess, "Popen", Process)
    monkeypatch.setattr(LlamaBackend, "ready", ready)
    monkeypatch.setattr(LlamaBackend, "initialize", initialize)
    with runtime.running(tmp_path, profile, **overrides):
        process, = launched
        assert "INTELLIGENCE_ADMIN_KEY" not in process.env
        args = process.args
        socket = Path(args[args.index("--host") + 1])
        assert socket.suffix == ".sock" and socket.parent.stat().st_mode & 0o077 == 0
        assert args[args.index("--device") + 1] == "none" and "--no-mmproj-offload" in args
        assert (args[args.index("--threads") + 1], args[args.index("--batch-size") + 1]) == values
    assert process.stopped and not socket.parent.exists()


@pytest.mark.parametrize("overrides", [{"threads": 2}, {"threads": 0, "batch_size": 128}])
def test_bad_profile_cannot_start(tmp_path, overrides):
    with pytest.raises(ValueError):
        with runtime.running(tmp_path, "default", **overrides):
            pytest.fail("invalid CPU settings accepted")


@pytest.mark.parametrize("stored", [
    None, "{", "[]", '{"threads":2}', '{"threads":2.0,"batch_size":512}',
    '{"threads":6,"batch_size":256}', '{"threads":2,"batch_size":128}',
])
def test_target_profile_requires_measured_pair(tmp_path, stored):
    if stored is not None:
        (tmp_path / "latitude-3420.json").write_text(stored)
    with pytest.raises(ValueError):
        with runtime.running(tmp_path, "latitude-3420"):
            pytest.fail("unmeasured profile accepted")
