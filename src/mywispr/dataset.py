import json
import wave
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, field_validator

from .shared_dataclasses import Clip

BATCHES = Path("data/batches")
GENERATION_TIMINGS = Path("data/tts/generation.jsonl")
TRANSCRIPTS = Path("transcripts")
TRAIN_REAL = "train-real"
TRAIN_SYNTHETIC = "train-synthetic"
TEST_REAL = "test-real"
TEST_SYNTHETIC = "test-synthetic"
SPLITS = (TRAIN_REAL, TRAIN_SYNTHETIC, TEST_REAL, TEST_SYNTHETIC)
TRANSCRIPT_PATHS = {split: TRANSCRIPTS / f"{split}.md" for split in SPLITS}


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    golden_transcript_path: Path
    audio_dir: Path
    model_transcript_path: Path

    @classmethod
    def from_directory(cls, directory: Path) -> Self:
        return cls(
            golden_transcript_path=directory / "golden.md",
            audio_dir=directory / "audio",
            model_transcript_path=directory / "model.md",
        )

    @field_validator("golden_transcript_path", "audio_dir", "model_transcript_path")
    @classmethod
    def project_relative(cls, path: Path) -> Path:
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Batch paths must be relative to the project root")
        return path


def transcript_lines(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not lines:
        raise ValueError(f"The transcript has no lines: {path}")
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"Blank transcript line {number} in {path}")
    return [line.strip() for line in lines]


def generation_events() -> list[dict[str, object]]:
    if not GENERATION_TIMINGS.is_file():
        return []
    return [
        json.loads(line)
        for line in GENERATION_TIMINGS.read_text(encoding="utf-8").splitlines()
    ]


def write_text_atomically(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_batch(transcript: Path) -> tuple[Batch, list[str]]:
    if transcript.suffix.lower() != ".md" or transcript.stem in {".", ".."}:
        raise ValueError("Provide a Markdown transcript with a .md extension")

    lines = transcript_lines(transcript)
    directory = BATCHES / transcript.stem
    batch = Batch.from_directory(directory)
    batch.audio_dir.mkdir(parents=True, exist_ok=True)
    if batch.golden_transcript_path.exists():
        if transcript_lines(batch.golden_transcript_path) != lines:
            raise ValueError(
                f"The transcript for {directory} changed. Use the original text or a new filename."
            )
    else:
        write_text_atomically(batch.golden_transcript_path, "\n".join(lines) + "\n")
    return batch, lines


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


def read_clips(batch: Batch) -> list[Clip]:
    golden = transcript_lines(batch.golden_transcript_path)
    return [
        Clip(path, line)
        for path, line in zip(
            numbered_audio(batch.audio_dir, len(golden)), golden, strict=True
        )
    ]


def read_split(split: str) -> list[Clip]:
    clips = read_clips(Batch.from_directory(BATCHES / split))
    if [clip.exact_transcript for clip in clips] != transcript_lines(
        TRANSCRIPT_PATHS[split]
    ):
        raise ValueError(f"Collected text differs from {TRANSCRIPT_PATHS[split]}")
    return clips


def read_batch(manifest: Path) -> list[Clip]:
    batch = Batch.model_validate_json(manifest.read_text(encoding="utf-8"))
    clips = read_clips(batch)
    if len(clips) != len(transcript_lines(batch.model_transcript_path)):
        raise ValueError(
            f"Golden and model transcript line counts differ for {manifest}"
        )
    return clips
