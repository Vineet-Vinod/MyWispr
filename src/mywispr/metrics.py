"""Measure transcript edits, recurring-term recall, and changes from stock Whisper."""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from .dataset import Clip


def edit_distance[T](left: Sequence[T], right: Sequence[T]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for index, left_item in enumerate(left, start=1):
        row = [index]
        for column, right_item in enumerate(right, start=1):
            row.append(
                min(
                    previous[column] + 1,
                    row[column - 1] + 1,
                    previous[column - 1] + (left_item != right_item),
                )
            )
        previous = row
    return previous[-1]


def words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).casefold().replace("’", "'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", normalized)


def term_words(text: str) -> list[str]:
    text = re.sub(r"(?i)\bc(?:\+\+|\s+plus\s+plus)(?!\w)", "cplusplus", text)
    text = re.sub(r"(?i)\bj\.?\s*t\.?\b", "jt", text)
    text = re.sub(r"(?i)\b(?:m|em)\s+map\b", "mmap", text)
    for term, spacing in (
        ("atcoder", "at coder"),
        ("leetcode", "leet code"),
        ("codeforces", "code forces"),
        ("addresssanitizer", "address sanitizer"),
    ):
        text = re.sub(rf"(?i)\b{spacing}\b", term, text)
    return [word.removesuffix("'s") for word in words(text)]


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


def occurrences(text: list[str], phrase: tuple[str, ...]) -> int:
    width = len(phrase)
    return sum(
        tuple(text[index : index + width]) == phrase
        for index in range(len(text) - width + 1)
    )


def correct_words(reference: list[str], prediction: list[str]) -> list[bool]:
    """Mark the reference words matched by a minimum-edit alignment."""
    # An edit outweighs every possible match, so matches only break ties.
    edit = len(reference) + 1
    distance = [[j * edit for j in range(len(prediction) + 1)]]
    for i, expected in enumerate(reference, 1):
        row = [i * edit]
        for j, actual in enumerate(prediction, 1):
            row.append(
                min(
                    distance[i - 1][j - 1] + (-1 if expected == actual else edit),
                    distance[i - 1][j] + edit,
                    row[j - 1] + edit,
                )
            )
        distance.append(row)

    i, j = len(reference), len(prediction)
    correct = [False] * i
    while i:
        if j and distance[i][j] == distance[i - 1][j - 1] + (
            -1 if reference[i - 1] == prediction[j - 1] else edit
        ):
            correct[i - 1] = reference[i - 1] == prediction[j - 1]
            i -= 1
            j -= 1
        elif distance[i][j] == distance[i - 1][j] + edit:
            i -= 1
        else:
            j -= 1
    return correct


def score_batch(
    clips: list[Clip], predictions: list[str], baseline: list[str] | None = None
) -> tuple[Counter[str], list[dict[str, object]]]:
    totals: Counter[str] = Counter()
    rows: list[dict[str, object]] = []
    if baseline is not None and len(baseline) != len(clips):
        raise ValueError("Baseline and candidate must score the same clips")

    for index, (clip, hypothesis) in enumerate(zip(clips, predictions, strict=True)):
        reference = unicodedata.normalize("NFC", clip.exact_transcript)
        hypothesis = unicodedata.normalize("NFC", hypothesis)
        expected, actual = words(reference), words(hypothesis)
        expected_terms, actual_terms = term_words(reference), term_words(hypothesis)
        counts = {
            "word_edits": edit_distance(expected, actual),
            "reference_words": len(expected),
            "character_edits": edit_distance(reference, hypothesis),
            "reference_characters": len(reference),
            "matched_terms": sum(
                min(occurrences(expected_terms, term), occurrences(actual_terms, term))
                for term in TERMS
            ),
            "reference_terms": sum(occurrences(expected_terms, term) for term in TERMS),
        }
        changes: dict[str, list[str]] = {}
        if baseline is not None:
            before = correct_words(expected, words(baseline[index]))
            after = correct_words(expected, actual)
            aligned = list(zip(expected, before, after, strict=True))
            wrong = [word for word, old, new in aligned if old and not new]
            fixed = [word for word, old, new in aligned if not old and new]
            counts["correct_words_became_incorrect"] = len(wrong)
            counts["incorrect_words_became_correct"] = len(fixed)
            changes = {"words_became_incorrect": wrong, "words_became_correct": fixed}
        totals.update(counts)
        rows.append(
            {
                "audio_path": clip.audio_path.as_posix(),
                "reference": reference,
                "hypothesis": hypothesis,
                **counts,
                **changes,
            }
        )
    return totals, rows


def rates(counts: Counter[str]) -> dict[str, float | None]:
    return {
        "wer": counts["word_edits"] / counts["reference_words"],
        "character_edits_per_100": 100
        * counts["character_edits"]
        / counts["reference_characters"],
        "recurring_term_accuracy": (
            counts["matched_terms"] / counts["reference_terms"]
            if counts["reference_terms"]
            else None
        ),
    }
