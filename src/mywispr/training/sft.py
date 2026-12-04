"""Train LoRA adapters to predict reference transcript tokens from audio."""

import mlx.core as mx

from ..dataset import Clip
from .common import Trainer, teacher_forcing, token_log_probs
from .whisper import EOS, MAX_NEW_TOKENS, PREFIX, Weights


def step(trainer: Trainer, audio: mx.array, clips: list[Clip]) -> float:
    targets = []
    for clip in clips:
        ids = trainer.tokenizer.encode(
            " " + clip.exact_transcript, add_special_tokens=False
        ).ids
        if len(ids) >= MAX_NEW_TOKENS or any(token >= EOS for token in ids):
            raise ValueError(
                f"Transcript is too long or contains reserved tokens: {clip.audio_path}"
            )
        targets.append(ids + [EOS])
    tokens, labels, mask = teacher_forcing(targets)

    def loss(adapters: Weights) -> mx.array:
        encoded = trainer.encode(audio, adapters)
        logits = trainer.model.decode(tokens, encoded, adapters)[:, len(PREFIX) - 1 :]
        return -mx.where(mask, token_log_probs(logits, labels), 0).sum() / mask.sum()

    return trainer.update(*mx.value_and_grad(loss)(trainer.adapters))
