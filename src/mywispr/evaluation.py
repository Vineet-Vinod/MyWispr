import json
import resource
import sys
import unicodedata
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from redwood.processing.utils import load_audio
from redwood.runtime import Model

from .dataset import (
    TEST_REAL,
    TEST_SYNTHETIC,
    generation_events,
    read_split,
)
from .inference import MODEL_DIR, REDWOOD_VERSION, base_checkpoint, compiled_checkpoint
from .metrics import edit_distance, term_words, words
from .shared_dataclasses import Clip

TERMS = {
    tuple(term_words(text))
    for text in (
        "Ryan",
        "Matt",
        "Walker",
        "Gabriel",
        "Aadhavan",
        "Arjun",
        "JT",
        "Ivan",
        "Abdul",
        "Srirama",
        "William",
        "Olivia",
        "C++",
        "mmap",
        "malloc",
        "realloc",
        "AtCoder",
        "LeetCode",
        "Codeforces",
        "Dijkstra",
        "Fenwick",
        "Bellman-Ford",
        "AddressSanitizer",
        "diarization",
        "sieve",
        "carriage return",
    )
}


@dataclass(frozen=True, slots=True)
class ClipScore:
    audio_path: str
    reference: str
    hypothesis: str
    word_edits: int
    reference_words: int
    character_edits: int
    reference_characters: int
    seconds: float
    audio_seconds: float
    matched_terms: int
    reference_terms: int


@dataclass(frozen=True, slots=True)
class Evaluation:
    model: str
    wer: float
    character_edits_per_100: float
    load_seconds: float
    first_clip_seconds: float
    median_clip_seconds: float | None
    real_time_factor: float
    peak_redwood_rss_bytes: int
    recurring_term_accuracy: float | None
    clips: list[ClipScore]


def occurrences(text: list[str], phrase: tuple[str, ...]) -> int:
    width = len(phrase)
    return sum(
        tuple(text[index : index + width]) == phrase
        for index in range(len(text) - width + 1)
    )


def peak_redwood_rss() -> int:
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return int(peak) * (1 if sys.platform == "darwin" else 1024)


def evaluate(
    model_path: Path, clips: list[Clip], terms: set[tuple[str, ...]]
) -> Evaluation:
    scores = []
    start = perf_counter()
    with Model[str, str](model_path) as model:
        load_seconds = perf_counter() - start
        for clip in clips:
            audio = load_audio(clip.audio_path)
            start = perf_counter()
            hypothesis = model.run(str(clip.audio_path)).strip()
            elapsed = perf_counter() - start

            reference = unicodedata.normalize("NFC", clip.exact_transcript)
            prediction = unicodedata.normalize("NFC", hypothesis)
            reference_words, predicted_words = words(reference), words(prediction)
            reference_terms = term_words(reference)
            predicted_terms = term_words(prediction)
            expected = [occurrences(reference_terms, term) for term in terms]
            recognized = [occurrences(predicted_terms, term) for term in terms]
            scores.append(
                ClipScore(
                    audio_path=clip.audio_path.as_posix(),
                    reference=reference,
                    hypothesis=hypothesis,
                    word_edits=edit_distance(reference_words, predicted_words),
                    reference_words=len(reference_words),
                    character_edits=edit_distance(reference, prediction),
                    reference_characters=len(reference),
                    seconds=elapsed,
                    audio_seconds=audio.samples.size / audio.sample_rate,
                    matched_terms=sum(
                        min(a, b) for a, b in zip(expected, recognized, strict=True)
                    ),
                    reference_terms=sum(expected),
                )
            )

    word_count = sum(clip.reference_words for clip in scores)
    if not word_count:
        raise ValueError("WER is undefined without any reference words")
    term_count = sum(clip.reference_terms for clip in scores)
    return Evaluation(
        model=str(model_path),
        wer=sum(clip.word_edits for clip in scores) / word_count,
        character_edits_per_100=100
        * sum(clip.character_edits for clip in scores)
        / sum(clip.reference_characters for clip in scores),
        load_seconds=load_seconds,
        first_clip_seconds=scores[0].seconds,
        median_clip_seconds=median(clip.seconds for clip in scores[1:])
        if len(scores) > 1
        else None,
        real_time_factor=sum(clip.seconds for clip in scores)
        / sum(clip.audio_seconds for clip in scores),
        peak_redwood_rss_bytes=peak_redwood_rss(),
        recurring_term_accuracy=sum(clip.matched_terms for clip in scores) / term_count
        if term_count
        else None,
        clips=scores,
    )


def compare(
    score: Evaluation, baseline: Evaluation, adapter_bytes: int
) -> dict[str, object]:
    adapter_mb = adapter_bytes / 1_000_000
    wer_delta = 100 * (baseline.wer - score.wer)
    char_delta = baseline.character_edits_per_100 - score.character_edits_per_100
    return {
        **asdict(score),
        "wer_improvement_pp": wer_delta,
        "character_edits_improvement_per_100": char_delta,
        "wer_improvement_pp_per_mb": wer_delta / adapter_mb,
        "character_edits_improvement_per_100_per_mb": char_delta / adapter_mb,
    }


def main() -> None:
    parser = ArgumentParser(
        description="Compare checkpoints on the real and synthetic test sets"
    )
    parser.add_argument(
        "checkpoints", type=Path, nargs="*", help="Defaults to all experiment runs"
    )
    parser.add_argument("--output", type=Path, default=Path("data/eval.json"))
    args = parser.parse_args()
    report_path: Path = args.output
    checkpoints: list[Path] = args.checkpoints or sorted(
        path.parent
        for path in Path("data/runs").glob("*/*/training.json")
        if (path.parent / "model.safetensors").is_file()
    )
    if report_path.exists():
        raise FileExistsError(report_path)
    splits = {split: read_split(split) for split in (TEST_REAL, TEST_SYNTHETIC)}
    base = base_checkpoint()
    events = generation_events()
    comparisons: list[dict[str, object]] = []
    with get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        compiled_base = compiled_checkpoint(base)
        baselines: dict[str, Evaluation] = {}
        for split, clips in splits.items():
            baselines[split] = pool.apply(evaluate, (compiled_base, clips, TERMS))
            print(f"baseline {split}  WER {baselines[split].wer:.2%}", flush=True)
        for checkpoint in checkpoints:
            training: dict[str, object] = json.loads(
                (checkpoint / "training.json").read_text(encoding="utf-8")
            )
            adapter_bytes = training["adapter_bytes"]
            if not isinstance(adapter_bytes, int) or adapter_bytes <= 0:
                raise ValueError(
                    f"Invalid adapter size in {checkpoint / 'training.json'}"
                )
            scores: dict[str, dict[str, object]] = {}
            with TemporaryDirectory(dir=MODEL_DIR) as temporary:
                compiled = compiled_checkpoint(checkpoint, Path(temporary) / "compiled")
                for split, clips in splits.items():
                    candidate: Evaluation = pool.apply(
                        evaluate, (compiled, clips, TERMS)
                    )
                    scores[split] = compare(candidate, baselines[split], adapter_bytes)
                    print(
                        f"{checkpoint.name} {split}  WER {candidate.wer:.2%}",
                        flush=True,
                    )
            comparisons.append(
                {
                    "checkpoint": checkpoint.as_posix(),
                    "training": training,
                    "test": scores,
                }
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as report:
        json.dump(
            {
                "redwood_version": REDWOOD_VERSION,
                "baseline": {
                    split: asdict(score) for split, score in baselines.items()
                },
                "checkpoints": comparisons,
                "generation_runs": [
                    event for event in events if event.get("kind") != "clip"
                ],
            },
            report,
            indent=2,
            ensure_ascii=False,
        )
        report.write("\n")
    print(report_path)
