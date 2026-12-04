"""Compile models for Redwood and run batched Whisper transcription on the CPU."""

import hashlib
import os
import resource
import shutil
import subprocess
import sys
import wave
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import Request, urlopen

from redwood.runtime import Model

REDWOOD_VERSION = version("redwood-trillim")
BULK_WORKERS = 16
MODEL_DIR = Path("data/models/whisper-small")
CHECKPOINT = MODEL_DIR / "checkpoint"
RDL = MODEL_DIR / "whisper.rdl"
BASELINE = MODEL_DIR / f"compiled-{REDWOOD_VERSION}"

_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
_HF_URL = f"https://huggingface.co/openai/whisper-small/resolve/{_REVISION}"
PROCESSOR_FILES = (
    "added_tokens.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "normalizer.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def download(url: str, path: Path, sha256: str | None = None) -> None:
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            request = Request(url, headers={"User-Agent": "MyWispr/0.1"})
            with urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, temporary)
            temporary.close()
            if sha256 is not None:
                verify_digest(pending, sha256)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def verify_digest(path: Path, expected: str) -> None:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def compiled_checkpoint(checkpoint: Path, output: Path = BASELINE) -> Path:
    if (output / "executable.json").is_file():
        return output
    download(
        "https://trillim.com/rdl/whisper.rdl",
        RDL,
        "5e040f42f88f282cd5f67a12dded0859f83fab81ef3fa00a90b280edc3b0b3d6",
    )
    return compile_model(RDL, checkpoint, output)


def compile_model(rdl: Path, checkpoint: Path, output: Path) -> Path:
    if (output / "executable.json").is_file():
        return output
    subprocess.run(
        [
            str(Path(sys.executable).with_name("redwood")),
            "compile",
            str(rdl.resolve()),
            f"checkpoint={checkpoint.resolve()}",
            "--output",
            str(output.resolve()),
        ],
        cwd=rdl.resolve().parent,
        check=True,
    )
    return output


def base_checkpoint() -> Path:
    for name in PROCESSOR_FILES:
        download(f"{_HF_URL}/{name}", CHECKPOINT / name)
    download(
        f"{_HF_URL}/model.safetensors?download=true",
        CHECKPOINT / "model.safetensors",
        "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
    )
    return CHECKPOINT


def decode_group(
    compiled: Path, paths: list[Path]
) -> tuple[list[tuple[str, float, float]], float, int]:
    results = []
    start = perf_counter()
    with Model[str, str](compiled, threads=1) as model:
        load_seconds = perf_counter() - start
        for path in paths:
            with wave.open(str(path), "rb") as wav:
                duration = wav.getnframes() / wav.getframerate()
            start = perf_counter()
            prediction = model.run(str(path))
            results.append(
                (
                    " ".join(prediction.splitlines()).strip(),
                    perf_counter() - start,
                    duration,
                )
            )
    rss = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return results, load_seconds, rss * (1 if sys.platform == "darwin" else 1024)


def decode(compiled: Path, paths: list[Path]) -> tuple[list[str], dict[str, object]]:
    workers = min(BULK_WORKERS, os.cpu_count() or 1, len(paths))
    start = perf_counter()
    with get_context("spawn").Pool(workers) as pool:
        groups = pool.starmap(
            decode_group,
            [(compiled, paths[index::workers]) for index in range(workers)],
        )
    wall_seconds = perf_counter() - start
    ordered = [
        groups[index % workers][0][index // workers] for index in range(len(paths))
    ]
    warm = [seconds for results, _, _ in groups for _, seconds, _ in results[1:]]
    audio_seconds = sum(duration for _, _, duration in ordered)
    return [text for text, _, _ in ordered], {
        "workers": workers,
        "threads_per_worker": 1,
        "load_seconds": max(seconds for _, seconds, _ in groups),
        "first_clip_seconds": ordered[0][1],
        "median_clip_seconds": median(warm) if warm else None,
        "real_time_factor": sum(seconds for _, seconds, _ in ordered) / audio_seconds,
        "peak_redwood_rss_bytes": max(rss for _, _, rss in groups),
        "batch_wall_seconds": wall_seconds,
        "batch_real_time_factor": wall_seconds / audio_seconds,
    }
