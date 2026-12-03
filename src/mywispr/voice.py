from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from redwood.processing.utils import load_audio
from redwood.runtime import Runtime

from .collect import capture
from .dataset import TRANSCRIPTS, write_text_atomically
from .inference import REDWOOD_VERSION, compile_model, download

VOICE_DIR = Path("data/voice")
RECORDING = VOICE_DIR / "reference.wav"
ENCODING = VOICE_DIR / "full-encoding.npy"
SAMPLE_RATE = 24_000
MAX_SECONDS = 150
SAMPLES_PER_FRAME = 1_920
MAX_SAMPLES = MAX_SECONDS * SAMPLE_RATE
MAX_VOICE_FRAMES = MAX_SAMPLES // SAMPLES_PER_FRAME

MODEL = Path("data/models/pocket-tts")
REVISION = "39592ff23c9ef80098bb74895d104c26275fe2c9"
LANGUAGE = "languages/english_2026-01"
RDL = {
    "pocket_tts_encoder": "cf248fccd1a1ed11d4d4cf61a5fdb63c2b8d4cad2b036f5f72f1131df4fe6a00",
    "pocket_tts": "ceb5b77f92e34db5cdb489cfb96545f747b46cb631809a0ca1caf82f1a283a79",
}


def pocket_model(name: str) -> tuple[Path, Path]:
    snapshot = snapshot_download(
        "kyutai/pocket-tts",
        revision=REVISION,
        allow_patterns=[f"{LANGUAGE}/model.safetensors", f"{LANGUAGE}/tokenizer.model"],
    )
    checkpoint = Path(snapshot) / LANGUAGE
    source = MODEL / f"{name}.rdl"
    download(f"https://trillim.com/rdl/{name}.rdl", source, RDL[name])
    graph = source.read_text()
    graph_name = f"{name}-full"
    if name == "pocket_tts_encoder":
        graph = graph.replace("MAX_SAMPLES = 240000", f"MAX_SAMPLES = {MAX_SAMPLES}")
        # Redwood's x86 projection needs contiguous rows after the transpose.
        graph = graph.replace(
            '    x = Linear(Permute(x, (1, 0)), W["flow_lm.speaker_proj_weight"])',
            "    x = Permute(x, (1, 0))\n"
            "    frames = Dim(x, 0)\n"
            "    x = Gather(x, indices=Reshape(Iota(frames), (frames, 1)))\n"
            '    x = Linear(x, W["flow_lm.speaker_proj_weight"])',
        )
        graph_name += "-contiguous"
    else:
        graph = graph.replace(
            "CAPACITY = MAX_TEXT + MAX_FRAMES + 512",
            f"CAPACITY = MAX_TEXT + MAX_FRAMES + {MAX_VOICE_FRAMES}",
        ).replace(
            "maximum_shape=(512, WIDTH)", f"maximum_shape=({MAX_VOICE_FRAMES}, WIDTH)"
        )
    rdl = MODEL / f"{graph_name}.rdl"
    write_text_atomically(rdl, graph)
    compiled = compile_model(rdl, checkpoint, MODEL / f"{graph_name}-{REDWOOD_VERSION}")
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
        capture([(RECORDING, script)], min_seconds=90, max_seconds=MAX_SECONDS)

    samples = load_audio(RECORDING, sample_rate=SAMPLE_RATE).samples
    if not 90 * SAMPLE_RATE <= len(samples) <= MAX_SAMPLES:
        raise ValueError(f"{RECORDING} must be 90–{MAX_SECONDS} seconds long")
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
