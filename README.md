# MyWispr

A single-speaker Whisper Small personalization study. Redwood runs English Pocket TTS and Whisper inference on the CPU. MLX trains the LoRA adapters. Run from the project root with Python 3.12 or newer on macOS or Linux.

```sh
uv sync --locked
```

Training uses MLX on Apple Silicon or its CPU backend on Linux. Linux recording may require your distribution's PortAudio runtime. The first model runs download and compile the pinned weights. For Pocket TTS voice cloning, accept the model access terms and run `uvx hf auth login` once. [Pocket TTS weights](https://huggingface.co/kyutai/pocket-tts)

## Record

```sh
uv run mywispr-collect transcripts/train-real.md
uv run mywispr-collect transcripts/test-real.md
```

The collector prints each passage in the terminal. Press Enter to start the first clip and after reading each line. Type `r` and press Enter to retry. Each take must last 15–30 seconds. Rerun the same command to resume from the first missing clip.

Each batch lives under `data/batches/<transcript-name>/`, with `golden.md` and an `audio/` directory.

## Generate and transcribe

```sh
uv run mywispr-generate --preview
uv run mywispr-transcribe data/tts/preview
uv run mywispr-generate
uv run mywispr-transcribe
```

The preview renders a few training passages containing names and technical terms. Listen to the WAVs in `data/tts/preview/audio/` before the full render. Generation uses only `train-real` for voice references. A small pronunciation map expands forms such as `C++` for Pocket TTS while the golden transcript keeps the exact written form. The full run renders 1,875 training and 175 test WAVs. Rerunning generation reuses matching audio and cached voice embeddings.

`mywispr-transcribe` processes all four batches by default. Pass a batch directory to process just that batch. It writes `model.md` and `batch.json` alongside the golden transcript. Line 1 maps to `audio/0001.wav`, line 2 to `audio/0002.wav`, and so on.

The generation log at `data/tts/generation.jsonl` records setup and encoding time, render wall time, and worker time and audio duration for each clip. Every invocation gets a separate run ID. Sum worker times to compare the cost of different synthetic subsets. Use the wall time to report the elapsed cost of a render.

Bulk voice encoding, synthesis, and Whisper transcription use up to 16 workers. Each worker keeps one Redwood model open and runs it on one CPU thread. Compiled models and voice caches use the installed Redwood version in their paths.

## Train and evaluate

```sh
uv run mywispr-experiment
uv run mywispr-ablation
uv run mywispr-eval
```

The full experiment crosses supervised fine-tuning and GRPO with encoder self-attention, decoder self-attention, cross-attention, all attention, and all attention plus MLPs. Each run starts from stock Whisper Small and uses all 2,000 training clips, rank 16, and seed 329. To run one pair, use `mywispr-experiment --objective sft --placement all-attention`. The trainers read the numbered audio and golden transcripts directly.

The scaling runs all use all-attention SFT and 500 updates at batch size 4. Hybrid runs present the same 125 real clips in the same slots and fill the other 1,875 slots by cycling through nested synthetic pools. The real-only control repeats the 125 real clips for the same update budget.

| Condition | Unique real clips | Unique synthetic clips |
| --- | ---: | ---: |
| Real only | 125 | 0 |
| 10% | 125 | 75 |
| 50% | 125 | 875 |
| 75% | 125 | 1,375 |
| 100% | 125 | 1,875 |

The ablation reuses the full all-attention SFT checkpoint for the 100% point. Finished runs are skipped on rerun. Checkpoints and training metadata live under `data/runs/`.

The evaluator writes `data/eval.json` with separate results for the 25 real and 175 synthetic test clips. It reports WER, character edits per 100 reference characters, recurring term recall, gains per adapter MB, latency, real-time factor, peak inference memory, and training and generation times. It evaluates all locally available checkpoints by default. Pass a checkpoint path to evaluate one run, or `--output data/eval-reproduced.json` to save a separate report.

Git tracks the study passages under `transcripts/`. Add paper outputs at these paths as the pipeline writes them.

| Output | Path |
| --- | --- |
| Golden transcripts and stock Whisper transcriptions | `data/batches/<split>/golden.md` and `data/batches/<split>/model.md` |
| TTS generation timings | `data/tts/generation.jsonl` |
| Training time and run statistics | `data/runs/<group>/<run>/training.json` |
| Checkpoint evaluations | `data/eval*.json` |

Audio, voice embeddings, and model weights stay in local storage under `data/`. Run lint and type checking with `uv run task check`.
