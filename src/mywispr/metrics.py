import re
import unicodedata
from collections.abc import Sequence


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
