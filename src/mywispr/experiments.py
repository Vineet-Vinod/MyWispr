from argparse import ArgumentParser
from itertools import cycle, islice
from pathlib import Path
from random import Random

from .dataset import TRAIN_REAL, TRAIN_SYNTHETIC, generation_events, read_split
from .shared_dataclasses import Clip
from .training import grpo, sft
from .training.common import SEED, train
from .training.whisper import PLACEMENTS

RUNS = Path("data/runs")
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


def render_seconds(clips: list[Clip]) -> float | None:
    timings: dict[str, float] = {}
    for event in generation_events():
        seconds = event.get("seconds")
        if event.get("kind") == "clip" and isinstance(seconds, (int, float)):
            timings[str(event["audio"])] = float(seconds)
    paths = [clip.audio_path.as_posix() for clip in clips]
    if any(path not in timings for path in paths):
        return None
    return sum((timings[path] for path in paths), 0.0)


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
            "synthetic_render_worker_seconds": render_seconds(synthetic[:size]),
        },
    )


def main() -> None:
    parser = ArgumentParser(
        description="Train the full placement and objective comparison"
    )
    parser.add_argument("--objective", choices=tuple(OBJECTIVES))
    parser.add_argument("--placement", choices=tuple(PLACEMENTS))
    args = parser.parse_args()
    real, synthetic = training_data()
    for objective in [args.objective] if args.objective else OBJECTIVES:
        for placement in [args.placement] if args.placement else PLACEMENTS:
            run(
                objective,
                placement,
                real,
                synthetic,
                SYNTHETIC_COUNT,
                RUNS / "full" / f"{objective}-{placement}",
            )


def ablation_main() -> None:
    parser = ArgumentParser(
        description="Train the fixed-update SFT synthetic-data ablation"
    )
    parser.parse_args()
    real, synthetic = training_data()
    for label, size in ABLATORS.items():
        run("sft", "all-attention", real, synthetic, size, RUNS / "ablation" / label)
    run(
        "sft",
        "all-attention",
        real,
        synthetic,
        SYNTHETIC_COUNT,
        RUNS / "full" / "sft-all-attention",
    )
