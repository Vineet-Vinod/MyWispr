import json
import os
import re
from argparse import ArgumentParser
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from random import Random
from time import perf_counter
from uuid import uuid4

import numpy as np
from huggingface_hub import snapshot_download
from numpy.typing import NDArray
from redwood.processing.preprocessing import pocket_tts
from redwood.processing.utils import load_audio
from redwood.runtime import Runtime

from .dataset import (
    GENERATION_TIMINGS,
    TEST_SYNTHETIC,
    TRAIN_REAL,
    TRAIN_SYNTHETIC,
    TRANSCRIPT_PATHS,
    Batch,
    generation_events,
    prepare_batch,
    read_split,
    transcript_lines,
    write_text_atomically,
    write_wav,
)
from .inference import BULK_WORKERS, REDWOOD_VERSION, compile_model, download
from .shared_dataclasses import Clip

MODEL = Path("data/models/pocket-tts")
TTS = Path("data/tts")
REVISION = "39592ff23c9ef80098bb74895d104c26275fe2c9"
LANGUAGE = "languages/english_2026-01"
SAMPLE_RATE = 24_000
VOICE_SAMPLES = 230_400
VOICE_FRAME = 1_920
SEED = 329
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
REFERENCE_TERMS = (
    "Aadhavan",
    "Srirama",
    "Abdul",
    "Ivan",
    "Arjun",
    "William",
    "Ryan",
    "Olivia",
    "JT",
    "Matt",
    "Walker",
    "Gabriel",
    "mmap",
    "LeetCode",
    "AtCoder",
    "Codeforces",
    "Fenwick",
    "Dijkstra",
    "Bellman-Ford",
    "carriage return",
    "AddressSanitizer",
    "malloc",
    "realloc",
    "C++",
    "long long",
    "diarization",
    "sieve",
)
RDL = {
    "encoder": (
        "pocket_tts_encoder",
        "cf248fccd1a1ed11d4d4cf61a5fdb63c2b8d4cad2b036f5f72f1131df4fe6a00",
    ),
    "generator": (
        "pocket_tts",
        "ceb5b77f92e34db5cdb489cfb96545f747b46cb631809a0ca1caf82f1a283a79",
    ),
}
type Voice = NDArray[np.float32]
type Render = tuple[Path, str, Path, Path, str]


def has_term(text: str, term: str) -> bool:
    return (
        re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE) is not None
    )


def spoken_text(text: str) -> str:
    for written, spoken in PRONUNCIATIONS.items():
        text = re.sub(rf"(?<!\w){re.escape(written)}(?!\w)", spoken, text)
    return text


def setup_models() -> Path:
    # Download only the files the English Redwood graphs use.
    snapshot = snapshot_download(
        "kyutai/pocket-tts",
        revision=REVISION,
        allow_patterns=[f"{LANGUAGE}/model.safetensors", f"{LANGUAGE}/tokenizer.model"],
    )
    checkpoint = Path(snapshot) / LANGUAGE
    for name, (asset, digest) in RDL.items():
        source = MODEL / f"{asset}.rdl"
        download(f"https://trillim.com/rdl/{asset}.rdl", source, digest)
        compile_model(source, checkpoint, MODEL / f"{name}-{REDWOOD_VERSION}")
    return checkpoint


def encode_voices(jobs: list[tuple[Path, Path]]) -> None:
    with Runtime(MODEL / f"encoder-{REDWOOD_VERSION}", threads=1) as encoder:
        for audio, path in jobs:
            samples = load_audio(audio, sample_rate=SAMPLE_RATE).samples[:VOICE_SAMPLES]
            samples = np.pad(samples, (0, -len(samples) % VOICE_FRAME))
            voice = encoder.run({"audio": samples[None, :]})["voice"]
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as file:
                np.save(file, voice, allow_pickle=False)
            temporary.replace(path)


def voice_bank(clips: list[Clip]) -> tuple[list[Path], int]:
    cache = TTS / "voices" / REDWOOD_VERSION
    cache.mkdir(parents=True, exist_ok=True)
    voices = []
    missing: dict[Path, Path] = {}
    for clip in clips:
        digest = sha256(clip.audio_path.read_bytes()).hexdigest()
        path = cache / f"{REVISION}-{digest}.npy"
        if not path.is_file():
            missing[path] = clip.audio_path
        voices.append(path)

    jobs = [(audio, path) for path, audio in missing.items()]
    if jobs:
        workers = min(BULK_WORKERS, os.cpu_count() or 1, len(jobs))
        print(
            f"Encoding {len(jobs)} voice references with {workers} Redwood workers.",
            flush=True,
        )
        with get_context("spawn").Pool(workers) as pool:
            pool.map(encode_voices, [jobs[slot::workers] for slot in range(workers)])
    return voices, len(jobs)


def reference_indices(lines: list[str], references: list[Clip]) -> list[int]:
    donors: dict[str, list[int]] = {
        term: [
            index
            for index, clip in enumerate(references)
            if has_term(clip.exact_transcript, term)
        ]
        for term in REFERENCE_TERMS
    }
    for term, matching in donors.items():
        targeted = [index for index in matching if index >= 100]
        donors[term] = targeted or matching
    rng = Random(SEED)
    indices = []
    for text in lines:
        matches = next(
            (
                choices
                for term, choices in donors.items()
                if choices and has_term(text, term)
            ),
            None,
        )
        indices.append(
            rng.choice(matches) if matches else rng.randrange(len(references))
        )
    return indices


def synthesis_samples(
    runtime: Runtime, checkpoint: Path, text: str, voice: Voice
) -> Voice:
    def infer(chunk: str) -> tuple[Voice, bool]:
        tokens = pocket_tts(
            spoken_text(chunk), assets={"tokenizer": checkpoint}, options={}
        )["tokens"]
        result = runtime.run({"tokens": tokens, "voice": voice})
        return np.asarray(result["audio"], dtype=np.float32).reshape(-1), bool(
            result["truncated"]
        )

    samples, truncated = infer(text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if (truncated or samples.size > 30 * SAMPLE_RATE) and len(sentences) > 1:
        chunks = [infer(sentence) for sentence in sentences]
        samples = np.concatenate([audio for audio, _ in chunks])
        truncated = any(cut for _, cut in chunks)
    if truncated or not 0 < samples.size <= 30 * SAMPLE_RATE:
        raise ValueError("Pocket TTS must return a complete clip of at most 30 seconds")
    if not np.isfinite(samples).all() or not samples.any():
        raise ValueError("Pocket TTS returned invalid audio")
    return samples


def preview_batch() -> tuple[Batch, list[str]]:
    lines = transcript_lines(TRANSCRIPT_PATHS[TRAIN_SYNTHETIC])
    examples = []
    for term in REFERENCE_TERMS:
        example = next((text for text in lines if has_term(text, term)), None)
        if example and example not in examples:
            examples.append(example)
    batch = Batch.from_directory(TTS / "preview")
    batch.audio_dir.mkdir(parents=True, exist_ok=True)
    write_text_atomically(batch.golden_transcript_path, "\n".join(examples) + "\n")
    return batch, examples


def record(run_id: str, event: dict[str, object]) -> None:
    # Each worker appends one short record per clip to the local timing log.
    record = json.dumps({"run": run_id, **event}) + "\n"
    with GENERATION_TIMINGS.open("ab", buffering=0) as log:
        log.write(record.encode())


def render(checkpoint: Path, run_id: str, jobs: list[Render]) -> None:
    with Runtime(MODEL / f"generator-{REDWOOD_VERSION}", threads=1) as runtime:
        for path, text, voice_path, reference_audio, input_hash in jobs:
            started = perf_counter()
            voice = np.load(voice_path, allow_pickle=False)
            try:
                samples = synthesis_samples(runtime, checkpoint, text, voice)
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from error
            pcm = np.rint(np.clip(samples, -1, 32767 / 32768) * 32768).astype("<i2")
            write_wav(path, pcm.tobytes(), SAMPLE_RATE)
            record(
                run_id,
                {
                    "kind": "clip",
                    "audio": path.as_posix(),
                    "voice": reference_audio.as_posix(),
                    "input_hash": input_hash,
                    "audio_seconds": samples.size / SAMPLE_RATE,
                    "seconds": perf_counter() - started,
                },
            )
            print(path, flush=True)


def generate(preview: bool) -> None:
    references = read_split(TRAIN_REAL)
    started = perf_counter()
    checkpoint = setup_models()
    setup_seconds = perf_counter() - started
    started = perf_counter()
    voices, encoded = voice_bank(references)
    encoding_seconds = perf_counter() - started
    batches = (
        [preview_batch()]
        if preview
        else [
            prepare_batch(TRANSCRIPT_PATHS[split])
            for split in (TRAIN_SYNTHETIC, TEST_SYNTHETIC)
        ]
    )
    completed = {
        event["audio"]: event.get("input_hash")
        for event in generation_events()
        if event["kind"] == "clip"
    }
    jobs: list[Render] = []
    for batch, lines in batches:
        for index, (text, voice_index) in enumerate(
            zip(lines, reference_indices(lines, references), strict=True), 1
        ):
            path = batch.audio_dir / f"{index:04}.wav"
            voice = voices[voice_index]
            input_hash = sha256(
                (
                    REDWOOD_VERSION
                    + RDL["generator"][1]
                    + RDL["encoder"][1]
                    + voice.stem
                    + spoken_text(text)
                ).encode()
            ).hexdigest()
            if path.is_file() and completed.get(path.as_posix()) == input_hash:
                continue
            if (batch.audio_dir.parent / "batch.json").is_file():
                raise ValueError(
                    f"{batch.audio_dir.parent} was already transcribed with different synthesis inputs"
                )
            jobs.append(
                (path, text, voice, references[voice_index].audio_path, input_hash)
            )

    workers = min(BULK_WORKERS, os.cpu_count() or 1, len(jobs))
    run_id = uuid4().hex
    record(
        run_id,
        {
            "kind": "setup",
            "redwood_version": REDWOOD_VERSION,
            "model_revision": REVISION,
            "reference_seed": SEED,
            "setup_seconds": setup_seconds,
            "encoding_seconds": encoding_seconds,
            "references_encoded": encoded,
            "workers": workers,
            "threads_per_worker": 1,
            "preview": preview,
        },
    )
    print(f"Rendering {len(jobs)} clips with {workers} Redwood workers.", flush=True)
    started = perf_counter()
    try:
        if workers:
            with get_context("spawn").Pool(workers) as pool:
                pool.starmap(
                    render,
                    [
                        (checkpoint, run_id, jobs[worker::workers])
                        for worker in range(workers)
                    ],
                )
    finally:
        rendered = sum(
            event.get("kind") == "clip" and event.get("run") == run_id
            for event in generation_events()
        )
        record(
            run_id,
            {
                "kind": "generation",
                "clips": rendered,
                "requested_clips": len(jobs),
                "wall_seconds": perf_counter() - started,
            },
        )


def main() -> None:
    parser = ArgumentParser(
        description="Generate synthetic training and test WAVs with Redwood"
    )
    parser.add_argument(
        "--preview", action="store_true", help="Render a short pronunciation preview"
    )
    args = parser.parse_args()
    try:
        generate(args.preview)
    except KeyboardInterrupt:
        parser.exit(130, "\nRerun the same command to resume generation.\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
