"""Implement Whisper Small and its LoRA placements in MLX."""

from pathlib import Path

import mlx.core as mx
from mlx import nn

LAYERS = 12
HEADS = 12
HEAD_WIDTH = 64
PREFIX = (50258, 50259, 50359, 50363)
EOS = 50257
MAX_NEW_TOKENS = 384
LORA_SCALE = 2.0
ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj")
ALL_ATTENTION = ("encoder.self_attn", "decoder.self_attn", "decoder.encoder_attn")
PLACEMENTS = {
    "encoder-attention": ("encoder.self_attn",),
    "decoder-attention": ("decoder.self_attn",),
    "cross-attention": ("decoder.encoder_attn",),
    "all-attention": ALL_ATTENTION,
    "all-attention-mlp": (*ALL_ATTENTION, "encoder.mlp", "decoder.mlp"),
}

type Weights = dict[str, mx.array]
type KeysValues = tuple[mx.array, mx.array]
type DecoderCache = list[tuple[KeysValues, KeysValues] | None]


def load_weights(path: Path) -> Weights:
    weights = mx.load(str(path))
    if not isinstance(weights, dict):
        raise TypeError(f"Expected named tensor weights in {path}")
    return weights


def new_adapters(weights: Weights, placement: str, rank: int) -> Weights:
    adapters: Weights = {}
    for target in PLACEMENTS[placement]:
        stack, module = target.split(".")
        projections = (
            ("fc1", "fc2")
            if module == "mlp"
            else tuple(f"{module}.{projection}" for projection in ATTENTION_PROJECTIONS)
        )
        for index in range(LAYERS):
            for projection in projections:
                name = f"model.{stack}.layers.{index}.{projection}"
                output_size, input_size = weights[f"{name}.weight"].shape
                scale = input_size**-0.5
                adapters[f"{name}.a"] = mx.random.uniform(
                    -scale, scale, shape=(rank, input_size)
                )
                adapters[f"{name}.b"] = mx.zeros((output_size, rank))
    return adapters


class WhisperSmall:
    def __init__(self, checkpoint: Path):
        self.weights = {
            name: weight.astype(mx.float16)
            for name, weight in load_weights(checkpoint).items()
        }
        self.convolutions = {
            name: mx.contiguous(
                self.weights[f"model.encoder.{name}.weight"].transpose(0, 2, 1)
            )
            for name in ("conv1", "conv2")
        }
        mx.eval(self.weights, self.convolutions)

    def encode(self, mel: mx.array, adapters: Weights) -> mx.array:
        x = mel.transpose(0, 2, 1).astype(mx.float16)
        for name, stride in (("conv1", 1), ("conv2", 2)):
            bias = self.weights[f"model.encoder.{name}.bias"]
            x = nn.gelu(
                mx.conv1d(x, self.convolutions[name], stride=stride, padding=1) + bias
            )

        x = x + self.weights["model.encoder.embed_positions.weight"]
        for index in range(LAYERS):
            block = f"model.encoder.layers.{index}"
            norm = self._norm(x, f"{block}.self_attn_layer_norm")
            attention = f"{block}.self_attn"
            values = self._keys_values(norm, attention, adapters)
            x = x + self._attention(norm, values, attention, adapters)
            x = x + self._mlp(x, block, adapters)
        return self._norm(x, "model.encoder.layer_norm")

    def decode(
        self,
        tokens: mx.array,
        encoded: mx.array,
        adapters: Weights,
        *,
        offset: int = 0,
        cache: DecoderCache | None = None,
    ) -> mx.array:
        embedding = self.weights["model.decoder.embed_tokens.weight"]
        positions = self.weights["model.decoder.embed_positions.weight"]
        x = embedding[tokens] + positions[offset : offset + tokens.shape[1]]
        for index in range(LAYERS):
            block = f"model.decoder.layers.{index}"
            self_attention = f"{block}.self_attn"
            cross_attention = f"{block}.encoder_attn"
            previous = cache[index] if cache is not None else None

            norm = self._norm(x, f"{block}.self_attn_layer_norm")
            keys, values = self._keys_values(norm, self_attention, adapters)
            if previous is None:
                cross = self._keys_values(encoded, cross_attention, adapters)
            else:
                (past_keys, past_values), cross = previous
                keys = mx.concatenate([past_keys, keys], axis=2)
                values = mx.concatenate([past_values, values], axis=2)
            if cache is not None:
                cache[index] = ((keys, values), cross)
            x = x + self._attention(
                norm,
                (keys, values),
                self_attention,
                adapters,
                causal=tokens.shape[1] > 1,
            )
            norm = self._norm(x, f"{block}.encoder_attn_layer_norm")
            x = x + self._attention(norm, cross, cross_attention, adapters)
            x = x + self._mlp(x, block, adapters)

        return self._norm(x, "model.decoder.layer_norm") @ embedding.T

    def _linear(self, x: mx.array, name: str, adapters: Weights) -> mx.array:
        y = x @ self.weights[f"{name}.weight"].T
        bias = self.weights.get(f"{name}.bias")
        if bias is not None:
            y = y + bias
        if f"{name}.a" in adapters:
            a = adapters[f"{name}.a"].astype(x.dtype)
            b = adapters[f"{name}.b"].astype(x.dtype)
            y = y + LORA_SCALE * ((x @ a.T) @ b.T)
        return y

    def _norm(self, x: mx.array, name: str) -> mx.array:
        return mx.fast.layer_norm(
            x, self.weights[f"{name}.weight"], self.weights[f"{name}.bias"], 1e-5
        )

    def _attention(
        self,
        x: mx.array,
        key_value: KeysValues,
        name: str,
        adapters: Weights,
        *,
        causal: bool = False,
    ) -> mx.array:
        q = self._attention_projection(x, f"{name}.q_proj", adapters)
        k, v = key_value
        attended = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=HEAD_WIDTH**-0.5, mask="causal" if causal else None
        )
        attended = attended.transpose(0, 2, 1, 3).reshape(x.shape)
        return self._linear(attended, f"{name}.out_proj", adapters)

    def _keys_values(self, x: mx.array, name: str, adapters: Weights) -> KeysValues:
        return (
            self._attention_projection(x, f"{name}.k_proj", adapters),
            self._attention_projection(x, f"{name}.v_proj", adapters),
        )

    def _attention_projection(
        self, x: mx.array, name: str, adapters: Weights
    ) -> mx.array:
        projected = self._linear(x, name, adapters)
        return projected.reshape(x.shape[0], x.shape[1], HEADS, HEAD_WIDTH).transpose(
            0, 2, 1, 3
        )

    def _mlp(self, x: mx.array, name: str, adapters: Weights) -> mx.array:
        x = self._norm(x, f"{name}.final_layer_norm")
        x = nn.gelu(self._linear(x, f"{name}.fc1", adapters))
        return self._linear(x, f"{name}.fc2", adapters)
