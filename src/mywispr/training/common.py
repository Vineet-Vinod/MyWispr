import json
import math
import random
import shutil
from argparse import ArgumentParser
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import cast

import mlx.core as mx
import numpy as np
from mlx.optimizers import Adam
from redwood.processing.preprocessing import whisper
from tokenizers import Tokenizer

from ..dataset import read_batch
from ..inference import PROCESSOR_FILES, base_checkpoint
from ..shared_dataclasses import Clip
from .whisper import (
    EOS,
    LORA_SCALE,
    PLACEMENTS,
    PREFIX,
    Weights,
    WhisperSmall,
    load_weights,
    new_adapters,
)

RANK = 16
BATCH_SIZE = 4
LEARNING_RATE = 3e-4
SEED = 329


class Trainer:
    def __init__(self, checkpoint: Path, placement: str):
        self.model = WhisperSmall(checkpoint / "model.safetensors")
        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        self.adapters = new_adapters(self.model.weights, placement, RANK)
        self.optimizer = Adam(learning_rate=LEARNING_RATE, bias_correction=True)
        self.updates = 0
        self.train_encoder = any(
            name.startswith("model.encoder.") for name in self.adapters
        )

    def encode(self, audio: mx.array, adapters: Weights) -> mx.array:
        if self.train_encoder:
            return self.model.encode(audio, adapters)
        return audio

    def update(self, loss: mx.array, gradients: Weights) -> float:
        self.adapters = cast(
            Weights, self.optimizer.apply_gradients(gradients, self.adapters)
        )
        mx.eval(loss, self.adapters, self.optimizer.state)
        value = float(loss.item().real)
        if not math.isfinite(value):
            raise RuntimeError("Non-finite training loss")
        self.updates += 1
        return value


type Step = Callable[[Trainer, mx.array, list[Clip]], float]


def mel_batch(clips: list[Clip], checkpoint: Path) -> mx.array:
    assets = {"features": checkpoint, "tokenizer": checkpoint}
    mels = []
    for clip in clips:
        mel = whisper(str(clip.audio_path), assets=assets, options={})["mel"]
        if not isinstance(mel, np.ndarray):
            raise TypeError("Redwood Whisper preprocessing did not return a mel array")
        mels.append(mx.array(mel))
    return mx.stack(mels)


def teacher_forcing(targets: list[list[int]]) -> tuple[mx.array, mx.array, mx.array]:
    inputs = []
    labels = []
    masks = []
    width = max(map(len, targets))
    for target in targets:
        padding = width - len(target)
        inputs.append([*PREFIX, *target[:-1], *([EOS] * padding)])
        labels.append(target + [EOS] * padding)
        masks.append([True] * len(target) + [False] * padding)
    return mx.array(inputs), mx.array(labels), mx.array(masks)


def token_log_probs(logits: mx.array, labels: mx.array) -> mx.array:
    logits = logits.astype(mx.float32)
    selected = mx.take_along_axis(logits, labels[..., None], axis=-1).squeeze(-1)
    return selected - mx.logsumexp(logits, axis=-1)


def run(objective: str, step: Step) -> None:
    parser = ArgumentParser(
        description=f"Train a Whisper Small checkpoint with {objective.upper()}"
    )
    parser.add_argument("placement", choices=tuple(PLACEMENTS))
    parser.add_argument("data", type=Path, help="Training batch.json")
    args = parser.parse_args()
    manifest: Path = args.data
    placement: str = args.placement
    clips = read_batch(manifest)
    output = (
        Path("data/runs") / manifest.resolve().parent.name / f"{objective}-{placement}"
    )
    random.Random(SEED).shuffle(clips)
    train(objective, placement, clips, output, step, {"data": manifest.as_posix()})


def train(
    objective: str,
    placement: str,
    clips: list[Clip],
    output: Path,
    step: Step,
    data: dict[str, object],
) -> None:
    if output.exists() and (
        not output.is_dir() or (output / "model.safetensors").exists()
    ):
        raise FileExistsError(output)
    if not clips:
        raise ValueError("Training requires at least one clip")

    checkpoint = base_checkpoint()
    mx.random.seed(SEED)
    mx.reset_peak_memory()
    start = perf_counter()
    trainer = Trainer(checkpoint, placement)
    batches = range(0, len(clips), BATCH_SIZE)
    for offset in batches:
        batch = clips[offset : offset + BATCH_SIZE]
        audio = mel_batch(batch, checkpoint)
        if not trainer.train_encoder:
            audio = trainer.model.encode(audio, {})
        mx.eval(audio)
        loss = step(trainer, audio, batch)
        print(
            f"{min(offset + BATCH_SIZE, len(clips))}/{len(clips)} clips  loss {loss:.4f}",
            flush=True,
        )

    training = {
        **data,
        "objective": objective,
        "placement": placement,
        "clips": len(clips),
        "batches": len(batches),
        "optimizer_updates": trainer.updates,
        "rank": RANK,
        "lora_scale": LORA_SCALE,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "mlx_version": version("mlx"),
        "trainable_parameters": sum(
            weight.size for weight in trainer.adapters.values()
        ),
        "training_seconds": perf_counter() - start,
        "peak_mlx_memory_bytes": mx.get_peak_memory(),
    }
    save_checkpoint(checkpoint, output, trainer.adapters, training)
    print(output)


def save_checkpoint(
    base: Path, output: Path, adapters: Weights, training: dict[str, object]
) -> None:
    weights = load_weights(base / "model.safetensors")
    for name, a in adapters.items():
        if name.endswith(".a"):
            layer = name[:-2]
            key = f"{layer}.weight"
            weights[key] = weights[key] + LORA_SCALE * (adapters[f"{layer}.b"] @ a)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        directory = Path(temporary)
        checkpoint = directory / "checkpoint"
        checkpoint.mkdir()
        for name in PROCESSOR_FILES:
            shutil.copyfile(base / name, checkpoint / name)
        adapter = directory / "adapter.safetensors"
        mx.save_safetensors(str(adapter), adapters)
        training["adapter_bytes"] = adapter.stat().st_size
        mx.save_safetensors(
            str(checkpoint / "model.safetensors"), weights, {"format": "pt"}
        )
        (checkpoint / "training.json").write_text(
            json.dumps(training, indent=2) + "\n", encoding="utf-8"
        )
        if not output.exists():
            checkpoint.rename(output)
        else:
            weights_path = output / "model.safetensors"
            if weights_path.exists():
                raise FileExistsError(weights_path)
            # A checkout can already contain training.json. Publish the weights last.
            for name in (*PROCESSOR_FILES, "training.json", weights_path.name):
                (checkpoint / name).replace(output / name)
