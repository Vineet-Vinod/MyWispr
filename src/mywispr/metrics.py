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
