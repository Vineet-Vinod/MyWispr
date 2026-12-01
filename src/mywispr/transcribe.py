from argparse import ArgumentParser
from pathlib import Path

from redwood.runtime import Model

from .dataset import Batch, numbered_audio, transcript_lines, write_text_atomically
from .inference import base_checkpoint, compiled_checkpoint


def main() -> None:
    parser = ArgumentParser(description="Transcribe a recorded batch with Redwood")
    parser.add_argument("batch_directory", type=Path)
    try:
        transcribe(parser.parse_args().batch_directory)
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
    predictions = []
    print(f"Transcribing {len(audio_paths)} clips with Redwood.", flush=True)
    with Model[str, str](compiled_checkpoint(base_checkpoint())) as model:
        for path in audio_paths:
            prediction = " ".join(model.run(str(path)).strip().splitlines())
            predictions.append(prediction or "<!-- empty transcript -->")

    write_text_atomically(batch.model_transcript_path, "\n".join(predictions) + "\n")
    write_text_atomically(manifest, batch.model_dump_json(indent=2) + "\n")
    print(manifest)
