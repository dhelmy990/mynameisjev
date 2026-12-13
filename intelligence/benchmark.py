"""CPU profile comparison. Supply benchmark.mp3 saying 'The number is seven.'"""

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Event
from time import perf_counter

from PIL import Image


_CONFIGS = ((4, 512), (2, 512), (4, 256), (2, 256))  # default first


def _hardware() -> dict:
    def dmi(field):
        try:
            return (Path("/sys/class/dmi/id") / field).read_text().strip()
        except OSError:
            return None

    def field(path, name):
        with Path(path).open() as source:
            return next((line.split(":", 1)[1].strip() for line in source if line.startswith(name)), None)

    return {
        "vendor": dmi("sys_vendor"),
        "product": dmi("product_name"),
        "cpu": field("/proc/cpuinfo", "model name"),
        "available_ram": field("/proc/meminfo", "MemAvailable:"),
    }


def _swap_pages() -> int:
    counters = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return int(counters["pswpin"]) + int(counters["pswpout"])


def _peak_rss(stop: Event) -> int:
    """Sample concurrent resident memory, including llama-server and transcription."""
    page_kib = os.sysconf("SC_PAGE_SIZE") // 1024
    peak = 0
    while True:
        pages = 0
        pending = [str(os.getpid())]
        while pending:
            pid = pending.pop()
            proc = Path("/proc") / pid
            try:
                pages += int((proc / "statm").read_text().split()[1])
                pending.extend((proc / "task" / pid / "children").read_text().split())
            except (FileNotFoundError, ProcessLookupError):
                continue  # short-lived decoder exited during sampling
        peak = max(peak, pages * page_kib)
        if stop.wait(0.1):
            return peak


def _cases(image: Path, audio: Path | None):
    app = "Use only the supplied evidence."
    suite = "Report the train's arrival."
    yield "text", {
        "flag": {
            "model": "jev", "instructions": [app, "What color is the flag?"],
            "choices": {"blue": "Blue", "red": "Red"},
        },
    }, "The flag is blue.", [], {"flag": "blue"}
    yield "mp3_image" if audio else "text_image", {
        "card": {
            "model": "llm",
            "instructions": [app, "Return the stated number and the color of the image."],
            "schema": {
                "type": "object",
                "properties": {
                    "number": {"type": "integer"},
                    "color": {"type": "string", "enum": ["blue", "red"]},
                },
                "required": ["number", "color"], "additionalProperties": False,
            },
        },
    }, "The number is seven.", [image], {"card": {"number": 7, "color": "red"}}
    yield "suite", {
        "status": {
            "model": "jev", "instructions": [app, suite, "Is the train early or late?"],
            "choices": {"early": "Early", "late": "Late"},
        },
        "platform": {
            "model": "llm", "instructions": [app, suite, "Return the platform number."],
            "schema": {"type": "integer"},
        },
    }, "The train arrived late at platform 3.", [], {"status": "late", "platform": 3}


def _measure(root: Path, image: Path, audio: Path | None, threads: int, batch_size: int) -> dict:
    from .runtime import running

    cases = list(_cases(image, audio))
    samples = {name: [] for name, *_ in cases}
    correct = total = 0
    swaps = _swap_pages()
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as sampler:
        peak = sampler.submit(_peak_rss, stop)
        try:
            start = perf_counter()
            with running(root, "default", threads=threads, batch_size=batch_size) as engine:
                startup = perf_counter() - start
                # One process-cold pass, then two interleaved warm passes in identical order.
                for _ in range(3):
                    for name, questions, text, images, expected in cases:
                        start = perf_counter()
                        if name == "mp3_image":
                            text = engine.transcribe(audio)
                        answers = engine.infer(questions, text, images)
                        samples[name].append(perf_counter() - start)
                        for key, wanted in expected.items():
                            answer = answers[key]
                            if questions[key]["model"] == "jev":
                                answer = answer["choice"]
                            correct += answer == wanted
                            total += 1
        finally:
            stop.set()
    warm = {name: times[1:] for name, times in samples.items()}
    latencies = sorted(t for times in warm.values() for t in times)
    return {
        "threads": threads, "batch_size": batch_size,
        "startup_s": startup,
        "cold_s": {name: times[0] for name, times in samples.items()},
        "warm_s": warm,
        "p50_s": median(latencies),
        "p95_s": latencies[math.ceil(len(latencies) * 0.95) - 1],
        "jobs_per_s": len(latencies) / sum(latencies),
        "accuracy": correct / total,
        "peak_rss_kib": peak.result(),
        "swap_pages": _swap_pages() - swaps,
    }


def _improves(row: dict, baseline: dict) -> bool:
    # Every answer must match ground truth on every pass, not just the overall score.
    return (
        row["accuracy"] == baseline["accuracy"] == 1
        and row["swap_pages"] == baseline["swap_pages"] == 0
        and row["jobs_per_s"] > baseline["jobs_per_s"]
        and row["p50_s"] <= baseline["p50_s"]
        and row["p95_s"] <= baseline["p95_s"]
        and row["startup_s"] <= baseline["startup_s"]
        and all(seconds <= baseline["cold_s"][name] for name, seconds in row["cold_s"].items())
        and all(median(times) <= median(baseline["warm_s"][name])
                for name, times in row["warm_s"].items())
    )


def benchmark(root: Path) -> dict:
    """Run the fixed matrix. Only a full run on the target can replace its profile."""
    hardware = _hardware()
    audio = root / "benchmark.mp3"
    if not audio.is_file():
        audio = None
    with TemporaryDirectory(dir=root) as work:
        image = Path(work) / "card.png"
        Image.new("RGB", (128, 128), "red").save(image)
        rows = [_measure(root, image, audio, *config) for config in _CONFIGS]
        candidates = [row for row in rows[1:] if _improves(row, rows[0])]
        selected = "default"
        if (candidates and audio and hardware["vendor"] == "Dell Inc."
                and hardware["product"] == "Latitude 3420"):
            winner = max(candidates, key=lambda row: row["jobs_per_s"])
            settings = {key: winner[key] for key in ("threads", "batch_size")}
            with NamedTemporaryFile(mode="w", dir=work, delete=False) as profile:
                json.dump(settings, profile)
            Path(profile.name).replace(root / "latitude-3420.json")
            selected = "latitude-3420"
    return {"hardware": hardware, "audio": audio is not None, "measurements": rows, "selected": selected}
