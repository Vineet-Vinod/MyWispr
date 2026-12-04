"""Run the LoRA placement grid and synthetic training data ablations."""

from itertools import cycle, islice
from pathlib import Path
from random import Random

from .dataset import RUNS, TRAIN_REAL, TRAIN_SYNTHETIC, Clip, read_split
from .training import grpo, sft
from .training.common import SEED, train
from .training.whisper import PLACEMENTS

OBJECTIVES = {"sft": sft.step, "grpo": grpo.step}
REAL_COUNT = 125
SYNTHETIC_COUNT = 1875
ABLATORS = {"real-only": 0, "10-percent": 75, "50-percent": 875, "75-percent": 1375}


def training_data() -> tuple[list[Clip], list[Clip]]:
    real = read_split(TRAIN_REAL)
    synthetic = read_split(TRAIN_SYNTHETIC)
    if (len(real), len(synthetic)) != (REAL_COUNT, SYNTHETIC_COUNT):
        raise ValueError(
            f"Expected {REAL_COUNT} real and {SYNTHETIC_COUNT} synthetic clips"
        )
    Random(SEED).shuffle(real)
    Random(SEED).shuffle(synthetic)
    return real, synthetic


def schedule(real: list[Clip], synthetic: list[Clip], size: int) -> list[Clip]:
    if size == 0:
        return list(islice(cycle(real), len(real) + len(synthetic)))

    # The real clips occupy the same slots at every synthetic pool size.
    real_slots = [True] * len(real) + [False] * len(synthetic)
    Random(SEED).shuffle(real_slots)
    real_draws = iter(real)
    synthetic_draws = cycle(synthetic[:size])
    return [
        next(real_draws if use_real else synthetic_draws) for use_real in real_slots
    ]


def run(
    objective: str,
    placement: str,
    real: list[Clip],
    synthetic: list[Clip],
    size: int,
    output: Path,
) -> None:
    if (output / "training.json").is_file() and (
        output / "model.safetensors"
    ).is_file():
        print(f"Already trained {output}.", flush=True)
        return
    train(
        objective,
        placement,
        schedule(real, synthetic, size),
        output,
        OBJECTIVES[objective],
        {
            "unique_real_clips": len(real),
            "unique_synthetic_clips": size,
            "real_presentations": len(real) if size else len(real) + len(synthetic),
            "synthetic_presentations": len(synthetic) if size else 0,
        },
    )


def main() -> None:
    real, synthetic = training_data()
    for objective in OBJECTIVES:
        for placement in PLACEMENTS:
            run(
                objective,
                placement,
                real,
                synthetic,
                SYNTHETIC_COUNT,
                RUNS / "full" / f"{objective}-{placement}",
            )
    for label, size in ABLATORS.items():
        run("sft", "all-attention", real, synthetic, size, RUNS / "ablation" / label)
