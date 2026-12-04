"""Generate synthetic training clips with Pocket TTS and the saved voice encoding."""

import os
import re
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from redwood.processing.preprocessing import pocket_tts
from redwood.runtime import Runtime

from .dataset import (
    TRAIN_SYNTHETIC,
    TRANSCRIPT_PATHS,
    numbered_audio,
    prepare_batch,
    write_json,
    write_text_atomically,
    write_wav,
)
from .inference import BULK_WORKERS
from .voice import ENCODING, SAMPLE_RATE, pocket_model

PRONUNCIATIONS = {
    "C++": "C plus plus",
    "mmap": "em map",
    "JT": "J T",
    "LeetCode": "leet code",
    "AtCoder": "at coder",
    "AddressSanitizer": "address sanitizer",
    "Dijkstra": "Dike struh",
    "Fenwick": "Fen wick",
}


def spoken_text(text: str) -> str:
    for written, spoken in PRONUNCIATIONS.items():
        text = re.sub(rf"(?<!\w){re.escape(written)}(?!\w)", spoken, text)
    return text


def synthesis_samples(
    runtime: Runtime, checkpoint: Path, text: str, voice: NDArray[np.float32]
) -> NDArray[np.float32]:
    def infer(passage: str) -> tuple[NDArray[np.float32], bool]:
        tokens = pocket_tts(
            spoken_text(passage), assets={"tokenizer": checkpoint}, options={}
        )["tokens"]
        result = runtime.run({"tokens": tokens, "voice": voice})
        audio = np.asarray(result["audio"], dtype=np.float32).reshape(-1)
        return audio, bool(result["truncated"])

    audio, truncated = infer(text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if (truncated or len(audio) > 30 * SAMPLE_RATE) and len(sentences) > 1:
        chunks = [infer(sentence) for sentence in sentences]
        audio = np.concatenate([chunk for chunk, _ in chunks])
        truncated = any(cut for _, cut in chunks)
    if truncated or not 0 < len(audio) <= 30 * SAMPLE_RATE:
        raise ValueError("Pocket TTS did not finish the passage within 30 seconds")
    if not np.isfinite(audio).all() or not audio.any():
        raise ValueError("Pocket TTS returned invalid audio")
    return audio


def render(checkpoint: Path, compiled: Path, jobs: list[tuple[Path, str]]) -> None:
    voice = np.load(ENCODING, allow_pickle=False)
    with Runtime(compiled, threads=1) as runtime:
        for path, text in jobs:
            try:
                audio = synthesis_samples(runtime, checkpoint, text, voice)
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from error
            pcm = np.rint(np.clip(audio, -1, 32767 / 32768) * 32768).astype("<i2")
            write_wav(path, pcm.tobytes(), SAMPLE_RATE)
            print(path, flush=True)


def main() -> None:
    if not ENCODING.is_file():
        raise SystemExit("Run voice-encode first.")

    directory, lines = prepare_batch(TRANSCRIPT_PATHS[TRAIN_SYNTHETIC])
    audio = directory / "audio"
    voice_hash = sha256(ENCODING.read_bytes()).hexdigest()
    marker = directory / "voice.sha256"
    if any(audio.glob("*.wav")) and (
        not marker.is_file() or marker.read_text().strip() != voice_hash
    ):
        raise SystemExit(f"Existing audio in {audio} uses a different voice encoding.")
    write_text_atomically(marker, voice_hash + "\n")

    jobs = []
    for number, text in enumerate(lines, 1):
        path = audio / f"{number:04}.wav"
        if not path.is_file():
            jobs.append((path, text))
    if jobs:
        checkpoint, compiled = pocket_model("pocket_tts")
        workers = min(BULK_WORKERS, os.cpu_count() or 1, len(jobs))
        print(
            f"Generating {len(jobs)} clips with {workers} Redwood workers.", flush=True
        )
        start = perf_counter()
        with get_context("spawn").Pool(workers) as pool:
            pool.starmap(
                render,
                [
                    (checkpoint, compiled, jobs[index::workers])
                    for index in range(workers)
                ],
            )
        write_json(
            Path("data/generation.json"),
            {
                "clips": len(lines),
                "rendered_clips": len(jobs),
                "seconds": perf_counter() - start,
            },
        )
    numbered_audio(audio, len(lines))
    print(f"{len(lines)} synthetic training clips are ready.")
