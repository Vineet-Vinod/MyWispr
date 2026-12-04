"""Define dataset splits and manage their transcripts, audio, and metadata files."""

import json
import wave
from pathlib import Path
from typing import NamedTuple

BATCHES = Path("data/batches")
RUNS = Path("data/runs")
EVAL_REPORT = Path("data/eval.json")
TRANSCRIPTS = Path("transcripts")
TRAIN_REAL = "train-real"
TRAIN_SYNTHETIC = "train-synthetic"
TEST_REAL = "test-real"
SPLITS = (TRAIN_REAL, TRAIN_SYNTHETIC, TEST_REAL)
TRANSCRIPT_PATHS = {split: TRANSCRIPTS / f"{split}.md" for split in SPLITS}


class Clip(NamedTuple):
    audio_path: Path
    exact_transcript: str


def transcript_lines(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not lines:
        raise ValueError(f"The transcript has no lines: {path}")
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"Blank transcript line {number} in {path}")
    return [line.strip() for line in lines]


def write_text_atomically(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, data: object) -> None:
    write_text_atomically(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def prepare_batch(transcript: Path) -> tuple[Path, list[str]]:
    if transcript.suffix.lower() != ".md" or transcript.stem in {".", ".."}:
        raise ValueError("Provide a Markdown transcript with a .md extension")

    lines = transcript_lines(transcript)
    directory = BATCHES / transcript.stem
    (directory / "audio").mkdir(parents=True, exist_ok=True)
    golden = directory / "golden.md"
    if golden.exists():
        if transcript_lines(golden) != lines:
            raise ValueError(
                f"The transcript for {directory} changed. Use the original text or a new filename."
            )
    else:
        write_text_atomically(golden, "\n".join(lines) + "\n")
    return directory, lines


def write_wav(output: Path, pcm: bytes | bytearray, rate: int) -> None:
    temporary = output.with_suffix(".wav.tmp")
    try:
        with wave.open(str(temporary), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(pcm)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def numbered_audio(directory: Path, count: int) -> list[Path]:
    paths = sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file()
            and not path.name.startswith(".")
            and path.suffix != ".tmp"
        ),
        key=lambda path: (len(path.stem), path.name),
    )
    if len(paths) != count:
        raise ValueError(
            f"Expected {count} audio files in {directory}, found {len(paths)}"
        )
    for number, path in enumerate(paths, start=1):
        if path.stem != f"{number:04}":
            raise ValueError(
                f"Expected audio file {number:04} in {directory}, found {path.name}"
            )
    return paths


def read_split(split: str) -> list[Clip]:
    directory = BATCHES / split
    golden = transcript_lines(directory / "golden.md")
    if golden != transcript_lines(TRANSCRIPT_PATHS[split]):
        raise ValueError(f"Collected text differs from {TRANSCRIPT_PATHS[split]}")
    return [
        Clip(path, line)
        for path, line in zip(
            numbered_audio(directory / "audio", len(golden)), golden, strict=True
        )
    ]
