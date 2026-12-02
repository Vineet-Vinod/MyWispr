import os
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path

from redwood.runtime import Model

from .dataset import (
    BATCHES,
    SPLITS,
    Batch,
    numbered_audio,
    transcript_lines,
    write_text_atomically,
)
from .inference import BULK_WORKERS, base_checkpoint, compiled_checkpoint


def decode(checkpoint: Path, paths: list[Path]) -> list[str]:
    with Model[str, str](checkpoint, threads=1) as model:
        return [
            " ".join(model.run(str(path)).strip().splitlines())
            or "<!-- empty transcript -->"
            for path in paths
        ]


def main() -> None:
    parser = ArgumentParser(
        description="Transcribe recorded or generated batches with Redwood"
    )
    parser.add_argument("batch_directory", type=Path, nargs="?")
    args = parser.parse_args()
    directories = (
        [args.batch_directory]
        if args.batch_directory
        else [BATCHES / split for split in SPLITS]
    )
    try:
        for directory in directories:
            transcribe(directory)
    except KeyboardInterrupt:
        parser.exit(130, "\nRerun the command to transcribe the batch.\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


def transcribe(directory: Path) -> None:
    batch = Batch.from_directory(directory)
    manifest = directory / "batch.json"
    if manifest.exists():
        print(f"Batch already finalized at {manifest}.")
        return

    lines = transcript_lines(batch.golden_transcript_path)
    audio_paths = numbered_audio(batch.audio_dir, len(lines))
    checkpoint = compiled_checkpoint(base_checkpoint())
    workers = min(BULK_WORKERS, os.cpu_count() or 1, len(audio_paths))
    print(
        f"Transcribing {len(audio_paths)} clips in {directory} with {workers} Redwood workers.",
        flush=True,
    )
    with get_context("spawn").Pool(workers) as pool:
        groups = pool.starmap(
            decode,
            [(checkpoint, audio_paths[slot::workers]) for slot in range(workers)],
        )
    predictions = [
        groups[index % workers][index // workers] for index in range(len(audio_paths))
    ]
    write_text_atomically(batch.model_transcript_path, "\n".join(predictions) + "\n")
    write_text_atomically(manifest, batch.model_dump_json(indent=2) + "\n")
    print(manifest)
