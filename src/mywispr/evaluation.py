"""Score adapted checkpoints against stock Whisper on the real test recordings."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .dataset import EVAL_REPORT, RUNS, TEST_REAL, read_split, write_json
from .inference import (
    MODEL_DIR,
    REDWOOD_VERSION,
    base_checkpoint,
    compiled_checkpoint,
    decode,
)
from .metrics import rates, score_batch


def main() -> None:
    checkpoints = sorted(
        path.parent
        for path in RUNS.glob("*/*/training.json")
        if (path.parent / "model.safetensors").is_file()
    )
    if not checkpoints:
        raise SystemExit("Run experiments first.")

    clips = read_split(TEST_REAL)
    audio = [clip.audio_path for clip in clips]
    base = base_checkpoint()
    baseline, timing = decode(compiled_checkpoint(base), audio)
    base_counts, base_rows = score_batch(clips, baseline)
    base_wer = base_counts["word_edits"] / base_counts["reference_words"]
    base_chars = (
        100 * base_counts["character_edits"] / base_counts["reference_characters"]
    )
    print(f"Stock Whisper on {len(clips)} real clips  WER {base_wer:.2%}", flush=True)

    results: list[dict[str, object]] = []
    report = {
        "redwood_version": REDWOOD_VERSION,
        "split": TEST_REAL,
        "baseline": {
            "checkpoint": str(base),
            **base_counts,
            **rates(base_counts),
            **timing,
            "clips": base_rows,
        },
        "expected_checkpoints": len(checkpoints),
        "checkpoints": results,
    }
    output = EVAL_REPORT
    write_json(output, report)
    for checkpoint in checkpoints:
        training: dict[str, object] = json.loads(
            (checkpoint / "training.json").read_text()
        )
        size = training["adapter_bytes"]
        if not isinstance(size, int) or size <= 0:
            raise ValueError(f"Invalid adapter size for {checkpoint}")

        with TemporaryDirectory(dir=MODEL_DIR) as temporary:
            compiled = compiled_checkpoint(checkpoint, Path(temporary) / "compiled")
            predictions, timing = decode(compiled, audio)
        counts, rows = score_batch(clips, predictions, baseline)
        wer = counts["word_edits"] / counts["reference_words"]
        char_edits = 100 * counts["character_edits"] / counts["reference_characters"]
        wer_gain = 100 * (base_wer - wer)
        char_gain = base_chars - char_edits
        adapter_mb = size / 1_000_000

        results.append(
            {
                "checkpoint": str(checkpoint),
                "training": training,
                **counts,
                **rates(counts),
                **timing,
                "wer_improvement_pp": wer_gain,
                "character_edits_improvement_per_100": char_gain,
                "wer_improvement_pp_per_mb": wer_gain / adapter_mb,
                "character_edits_improvement_per_100_per_mb": char_gain / adapter_mb,
                "clips": rows,
            }
        )
        write_json(output, report)
        print(f"{checkpoint.name}  WER {wer:.2%}", flush=True)
    print(output)
