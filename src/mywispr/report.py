"""Print the manuscript's results tables from the saved evaluation."""

import json
import sys
from collections.abc import Sequence
from typing import Literal, NotRequired, TypedDict

from .dataset import EVAL_REPORT, RUNS

PLACEMENTS = {
    "encoder-attention": "Encoder attention",
    "decoder-attention": "Decoder attention",
    "cross-attention": "Cross-attention",
    "all-attention": "All attention",
    "all-attention-mlp": "All attention + MLP",
}
ACCURACY_HEADERS = ("WER (%)", "NCLD", "Recall (%)", "Fixed", "New errors")
ACCURACY_BEST: tuple[Literal["min", "max"], ...] = ("min", "min", "max", "max", "min")


class ClipCounts(TypedDict):
    reference_terms: int
    reference_words: int
    word_edits: int


class Measurements(TypedDict):
    wer: float
    character_edits_per_100: float
    recurring_term_accuracy: float | None
    median_clip_seconds: float
    batch_wall_seconds: float
    peak_redwood_rss_bytes: int
    clips: list[ClipCounts]
    incorrect_words_became_correct: NotRequired[int]
    correct_words_became_incorrect: NotRequired[int]


class TrainingSummary(TypedDict):
    adapter_bytes: int
    training_seconds: float
    unique_synthetic_clips: int
    real_presentations: int


class Checkpoint(Measurements):
    checkpoint: str
    training: TrainingSummary
    wer_improvement_pp_per_mb: float
    character_edits_improvement_per_100_per_mb: float


class Evaluation(TypedDict):
    baseline: Measurements
    checkpoints: list[Checkpoint]


def print_table(
    title: str,
    headers: tuple[str, ...],
    rows: Sequence[tuple[str, ...]],
    best: tuple[Literal["min", "max"] | None, ...],
) -> None:
    widths = [max(map(len, column)) for column in zip(headers, *rows, strict=True)]
    winners: list[float | None] = []
    for column, direction in zip(zip(*rows, strict=True), best, strict=True):
        if direction is None:
            winners.append(None)
            continue
        values = (float(cell) for cell in column if cell != "--")
        winners.append((min if direction == "min" else max)(values, default=None))

    print(f"\n{title}")
    bold = sys.stdout.isatty()
    for row_number, row in enumerate([headers, *rows]):
        cells = []
        for index, (cell, width, winner) in enumerate(
            zip(row, widths, winners, strict=True)
        ):
            aligned = cell.ljust(width) if index == 0 else cell.rjust(width)
            if (
                bold
                and row_number
                and winner is not None
                and cell != "--"
                and float(cell) == winner
            ):
                aligned = f"\033[1m{aligned}\033[0m"
            cells.append(aligned)
        print("  ".join(cells))


def accuracy(run: Measurements) -> tuple[str, ...]:
    recall = run["recurring_term_accuracy"]
    return (
        f"{100 * run['wer']:.2f}",
        f"{run['character_edits_per_100']:.2f}",
        "--" if recall is None else f"{100 * recall:.1f}",
        str(run.get("incorrect_words_became_correct", "--")),
        str(run.get("correct_words_became_incorrect", "--")),
    )


def inference(run: Measurements) -> tuple[str, str, str]:
    return (
        f"{run['median_clip_seconds']:.2f}",
        f"{run['batch_wall_seconds']:.1f}",
        f"{run['peak_redwood_rss_bytes'] / 2**30:.2f}",
    )


def wer_without_terms(run: Measurements) -> str:
    clips = [clip for clip in run["clips"] if clip["reference_terms"] == 0]
    words = sum(clip["reference_words"] for clip in clips)
    edits = sum(clip["word_edits"] for clip in clips)
    return f"{100 * edits / words:.2f}" if words else "--"


def main() -> None:
    try:
        report: Evaluation = json.loads(EVAL_REPORT.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(f"{EVAL_REPORT} is missing. Run uv run eval first.") from None

    stock = report["baseline"]
    runs = {
        run["checkpoint"].removeprefix(f"{RUNS}/"): run for run in report["checkpoints"]
    }
    objectives = ("sft", "grpo")
    ablations = (
        "ablation/real-only",
        "ablation/10-percent",
        "ablation/50-percent",
        "ablation/75-percent",
        "full/sft-all-attention",
    )
    full = [
        f"full/{objective}-{placement}"
        for objective in objectives
        for placement in PLACEMENTS
    ]
    if missing := next(
        (name for name in (*full, *ablations) if name not in runs), None
    ):
        raise SystemExit(
            f"{EVAL_REPORT} is missing {missing}. Run experiments and eval first."
        )

    wer, ncld, recall, *_ = accuracy(stock)
    print("Transcription accuracy")
    print(
        f"Stock Whisper  WER {wer}%  NCLD {ncld}  Recall {recall}{'%' if recall != '--' else ''}"
    )
    print(
        "Fixed and New errors count reference words that changed relative to stock Whisper."
    )
    resources = [("Stock Whisper", "--", "--", "--", *inference(stock))]
    for objective in objectives:
        rows = []
        for placement, label in PLACEMENTS.items():
            run = runs[f"full/{objective}-{placement}"]
            training = run["training"]
            rows.append(
                (
                    label,
                    f"{training['adapter_bytes'] / 1_000_000:.2f}",
                    *accuracy(run),
                )
            )
            resources.append(
                (
                    f"{objective.upper()}, {label}",
                    f"{training['training_seconds'] / 60:.1f}",
                    f"{run['wer_improvement_pp_per_mb']:.3f}",
                    f"{run['character_edits_improvement_per_100_per_mb']:.3f}",
                    *inference(run),
                )
            )
        print_table(
            objective.upper(),
            ("Placement", "MB", *ACCURACY_HEADERS),
            rows,
            (None, "min", *ACCURACY_BEST),
        )

    print_table(
        "Training and inference resources",
        (
            "Checkpoint",
            "Train (min)",
            "WER gain/MB",
            "Char gain/MB",
            "Clip (s)",
            "Batch (s)",
            "RSS (GiB)",
        ),
        resources,
        (None, "min", "max", "max", "min", "min", "min"),
    )
    scaling = [
        ("Stock Whisper", "--", "--", *accuracy(stock), wer_without_terms(stock))
    ]
    for name in ablations:
        run = runs[name]
        training = run["training"]
        scaling.append(
            (
                "All-attention SFT",
                f"{training['unique_synthetic_clips']:,}",
                f"{training['real_presentations']:,}",
                *accuracy(run),
                wer_without_terms(run),
            )
        )
    print_table(
        "Synthetic data ablation (last column covers clips without tracked terms)",
        ("Model", "Synth clips", "Real draws", *ACCURACY_HEADERS, "WER w/o terms (%)"),
        scaling,
        (None, None, None, *ACCURACY_BEST, "min"),
    )
