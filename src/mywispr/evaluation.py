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

from .dataset import read_batch, transcript_lines
from .inference import MODEL_DIR, base_checkpoint, compiled_checkpoint
from .metrics import edit_distance, words
from .shared_dataclasses import Clip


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
            expected = [occurrences(reference_words, term) for term in terms]
            recognized = [occurrences(predicted_words, term) for term in terms]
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


def main() -> None:
    parser = ArgumentParser(
        description="Score Whisper Small checkpoints on a held-out batch"
    )
    parser.add_argument("holdout", type=Path, help="Held-out batch.json")
    parser.add_argument("report", type=Path, help="Output JSON report")
    parser.add_argument(
        "checkpoints",
        type=Path,
        nargs="*",
        help="Merged checkpoints to compare against the baseline",
    )
    args = parser.parse_args()
    holdout: Path = args.holdout
    report_path: Path = args.report
    checkpoints: list[Path] = args.checkpoints
    if report_path.exists():
        raise FileExistsError(report_path)

    clips = read_batch(holdout)
    terms_file = holdout.with_name("terms.txt")
    terms = (
        {tuple(words(line)) for line in transcript_lines(terms_file)} - {()}
        if terms_file.exists()
        else set()
    )
    base = base_checkpoint()
    comparisons = []
    with get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        baseline: Evaluation = pool.apply(
            evaluate, (compiled_checkpoint(base), clips, terms)
        )
        print(
            f"baseline  WER {baseline.wer:.2%}  character edits/100 {baseline.character_edits_per_100:.2f}",
            flush=True,
        )
        for checkpoint in checkpoints:
            training: dict[str, object] = json.loads(
                (checkpoint / "training.json").read_text(encoding="utf-8")
            )
            adapter_bytes = training["adapter_bytes"]
            if not isinstance(adapter_bytes, int) or adapter_bytes <= 0:
                raise ValueError(
                    f"Invalid adapter size in {checkpoint / 'training.json'}"
                )
            with TemporaryDirectory(dir=MODEL_DIR) as temporary:
                compiled = compiled_checkpoint(checkpoint, Path(temporary) / "compiled")
                candidate: Evaluation = pool.apply(evaluate, (compiled, clips, terms))
            wer_delta = 100 * (baseline.wer - candidate.wer)
            char_delta = (
                baseline.character_edits_per_100 - candidate.character_edits_per_100
            )
            adapter_mb = adapter_bytes / 1_000_000
            comparisons.append(
                {
                    **asdict(candidate),
                    "model": checkpoint.as_posix(),
                    "training": training,
                    "wer_improvement_pp": wer_delta,
                    "character_edits_improvement_per_100": char_delta,
                    "wer_improvement_pp_per_mb": wer_delta / adapter_mb,
                    "character_edits_improvement_per_100_per_mb": char_delta
                    / adapter_mb,
                }
            )
            print(
                f"{checkpoint.name}  WER {candidate.wer:.2%}  character edits/100 {candidate.character_edits_per_100:.2f}",
                flush=True,
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as report:
        json.dump(
            {
                "holdout": holdout.as_posix(),
                "baseline": asdict(baseline),
                "checkpoints": comparisons,
            },
            report,
            indent=2,
            ensure_ascii=False,
        )
        report.write("\n")
    print(report_path)
