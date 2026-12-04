"""Sample transcripts and update LoRA adapters using character-edit rewards."""

from statistics import fmean, pstdev
from typing import cast

import mlx.core as mx

from ..dataset import Clip
from ..metrics import edit_distance
from .common import Trainer, teacher_forcing, token_log_probs
from .whisper import EOS, LAYERS, MAX_NEW_TOKENS, PREFIX, DecoderCache, Weights

GROUP_SIZE = 4
POLICY_UPDATES = 2


def sample_group(trainer: Trainer, encoded: mx.array) -> list[list[int]]:
    encoded = mx.repeat(encoded, GROUP_SIZE, axis=0)
    tokens = mx.broadcast_to(mx.array([PREFIX]), (GROUP_SIZE, len(PREFIX)))
    cache: DecoderCache = [None] * LAYERS
    results: list[list[int]] = [[] for _ in range(GROUP_SIZE)]
    offset = 0
    for _ in range(MAX_NEW_TOKENS):
        logits = trainer.model.decode(
            tokens, encoded, trainer.adapters, offset=offset, cache=cache
        )
        sampled = mx.random.categorical(logits[:, -1, : EOS + 1].astype(mx.float32))
        mx.eval(sampled, cache)
        offset += tokens.shape[1]
        for result, pick in zip(
            results, cast(list[int], sampled.tolist()), strict=True
        ):
            if not result or result[-1] != EOS:
                result.append(pick)
        if all(result[-1] == EOS for result in results):
            break
        tokens = sampled[:, None]
    return results


def step(trainer: Trainer, audio: mx.array, clips: list[Clip]) -> float:
    encoded = trainer.encode(audio, trainer.adapters)
    rollouts = []
    advantages: list[float] = []
    for index, clip in enumerate(clips):
        candidates = sample_group(trainer, encoded[index : index + 1])
        reference = clip.exact_transcript
        rewards = [
            -edit_distance(
                trainer.tokenizer.decode(ids, skip_special_tokens=True).strip(),
                reference,
            )
            / len(reference)
            for ids in candidates
        ]
        mean, scale = fmean(rewards), max(pstdev(rewards), 1e-6)
        advantages.extend((reward - mean) / scale for reward in rewards)
        rollouts.extend(candidates)

    tokens, labels, mask = teacher_forcing(rollouts)
    relative = mx.array(advantages)[:, None]

    def log_probs(features: mx.array, adapters: Weights) -> mx.array:
        expanded = mx.repeat(features, GROUP_SIZE, axis=0)
        logits = trainer.model.decode(tokens, expanded, adapters)[
            :, len(PREFIX) - 1 :, : EOS + 1
        ]
        return token_log_probs(logits, labels)

    old = log_probs(encoded, trainer.adapters)
    reference_log_probs = log_probs(trainer.encode(audio, {}), {})
    mx.eval(old, reference_log_probs)

    def loss(adapters: Weights) -> mx.array:
        policy = log_probs(trainer.encode(audio, adapters), adapters)
        ratio = mx.exp(policy - old)
        surrogate = mx.minimum(ratio * relative, mx.clip(ratio, 0.8, 1.2) * relative)
        delta = reference_log_probs - policy
        terms = mx.where(mask, -surrogate + 0.04 * (mx.expm1(delta) - delta), 0)
        return (terms.sum(axis=1) / mask.sum(axis=1)).mean()

    gradients = mx.value_and_grad(loss)
    for _ in range(POLICY_UPDATES):
        value = trainer.update(*gradients(trainer.adapters))
    return value
