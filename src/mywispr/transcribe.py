"""Transcribe each dataset split with stock Whisper and save baseline scores."""

from pathlib import Path

from .dataset import BATCHES, SPLITS, read_split, write_json, write_text_atomically
from .inference import REDWOOD_VERSION, base_checkpoint, compiled_checkpoint, decode
from .metrics import rates, score_batch


def main() -> None:
    batches = {split: read_split(split) for split in SPLITS}
    compiled = compiled_checkpoint(base_checkpoint())
    results = {}
    for split, clips in batches.items():
        directory = BATCHES / split
        print(f"Transcribing {len(clips)} clips in {directory}", flush=True)
        predictions, timing = decode(compiled, [clip.audio_path for clip in clips])
        counts, _ = score_batch(clips, predictions)
        lines = [text or "<!-- empty transcript -->" for text in predictions]
        write_text_atomically(directory / "model.md", "\n".join(lines) + "\n")
        write_json(
            directory / "batch.json",
            {
                "golden_transcript_path": str(directory / "golden.md"),
                "audio_dir": str(directory / "audio"),
                "model_transcript_path": str(directory / "model.md"),
            },
        )
        results[split] = {"clips": len(clips), **counts, **rates(counts), **timing}
        print(
            f"{split} WER {counts['word_edits'] / counts['reference_words']:.2%}",
            flush=True,
        )
    write_json(
        Path("data/baseline.json"),
        {"redwood_version": REDWOOD_VERSION, "splits": results},
    )
