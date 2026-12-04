"""Record and encode a reference clip with Pocket TTS for voice cloning."""

from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from redwood.processing.utils import load_audio
from redwood.runtime import Runtime

from .collect import capture
from .dataset import TRANSCRIPTS
from .inference import REDWOOD_VERSION, compile_model

VOICE_DIR = Path("data/voice")
RECORDING = VOICE_DIR / "reference.wav"
ENCODING = VOICE_DIR / "full-encoding.npy"
SAMPLE_RATE = 24_000
MIN_SECONDS = 25
MAX_SECONDS = 30
SAMPLES_PER_FRAME = 1_920
MAX_SAMPLES = MAX_SECONDS * SAMPLE_RATE

MODEL = Path("data/models/pocket-tts")
REVISION = "39592ff23c9ef80098bb74895d104c26275fe2c9"
LANGUAGE = "languages/english_2026-01"


def pocket_model(name: str) -> tuple[Path, Path]:
    snapshot = snapshot_download(
        "kyutai/pocket-tts",
        revision=REVISION,
        allow_patterns=[f"{LANGUAGE}/model.safetensors", f"{LANGUAGE}/tokenizer.model"],
    )
    checkpoint = Path(snapshot) / LANGUAGE
    rdl = Path(__file__).with_name(f"{name}.rdl")
    compiled = compile_model(rdl, checkpoint, MODEL / f"{name}-{REDWOOD_VERSION}")
    return checkpoint, compiled


def main() -> None:
    if ENCODING.is_file():
        print(f"Voice encoding ready at {ENCODING}")
        return

    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    if not RECORDING.is_file():
        script = (
            (TRANSCRIPTS / "voice-reference.md").read_text(encoding="utf-8").strip()
        )
        capture([(RECORDING, script)], min_seconds=MIN_SECONDS, max_seconds=MAX_SECONDS)

    samples = load_audio(RECORDING, sample_rate=SAMPLE_RATE).samples
    if not MIN_SECONDS * SAMPLE_RATE <= len(samples) <= MAX_SAMPLES:
        raise ValueError(
            f"{RECORDING} must be {MIN_SECONDS}–{MAX_SECONDS} seconds long"
        )
    samples = np.pad(samples, (0, -len(samples) % SAMPLES_PER_FRAME))
    _, compiled = pocket_model("pocket_tts_encoder")
    with Runtime(compiled) as encoder:
        voice = encoder.run({"audio": samples[None, :]})["voice"]
    if len(voice) != len(samples) // SAMPLES_PER_FRAME:
        raise RuntimeError("Pocket TTS did not encode the entire recording")

    temporary = ENCODING.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.save(file, voice, allow_pickle=False)
    temporary.replace(ENCODING)
    print(f"Saved {len(voice):,} frames to {ENCODING}")
