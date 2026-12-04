# MyWispr

A single-speaker Whisper Small personalization study. [Redwood](https://github.com/Trillim/Redwood) runs Pocket TTS and Whisper on the CPU. The RDL model definitions are bundled in `src/mywispr`. MLX trains the LoRA adapters. Use Python 3.12 or newer on macOS or Linux.

## Setup

```sh
uv sync --locked
```

Run from the project root. Linux recording may need PortAudio installed. Voice cloning requires accepting the Pocket TTS model terms and signing in with `uvx hf auth login`. [Pocket TTS weights](https://huggingface.co/kyutai/pocket-tts)

## Experiment Reproduction

Run these commands in order to run the personalization experiment using your data. Data will stay local on the device and will not be shared with anyone.

```sh
uv run collect transcripts/train-real.md
uv run collect transcripts/test-real.md
uv run voice-encode
uv run generate
uv run transcribe
uv run experiments
uv run eval
uv run tables
```

- `collect` prints one passage at a time. Press Enter to start, then press Enter after each 15–30 second take. Type `r` to retry a take. Run the same command to resume.
- `voice-encode` prints [the reference script](transcripts/voice-reference.md) and records a 25–30 second take. It saves the recording to `data/voice/reference.wav` and encodes the entire take to `data/voice/full-encoding.npy`.
- `generate` uses that encoding for the 1,875 synthetic training passages. It resumes missing clips and writes wall time to `data/generation.json`.
- `transcribe` runs stock Whisper on the 2,000 training and 125 real test clips. It writes `model.md` and `batch.json` in each batch and corpus scores to `data/baseline.json`.
- `experiments` trains five LoRA placements with SFT and GRPO, then runs the all-attention SFT ablations. Every run uses rank 16 and seed 329. It skips completed runs in `data/runs/`.
- `eval` scores each checkpoint on the 125 real test clips and writes `data/eval.json`. The report includes WER, character edits per 100 characters, recurring-term recall, gains per adapter MB, inference timings, and memory use. It also counts correct words that became incorrect and incorrect words that became correct, based on separate alignments of stock and tuned predictions to the same reference. Insertions contribute to WER. The two change counts track reference word positions.
- `tables` reads `data/eval.json` and prints the paper's accuracy, resource, and synthetic data ablation tables in the terminal. You can also run it directly against the committed study results.

The SFT ablation holds training at 500 updates with four clips per batch. The real-only run repeats the 125 human clips. The hybrid runs use nested pools of 75, 875, 1,375, and 1,875 synthetic clips with the real clips in fixed slots. The 100% point uses the full all-attention SFT run.
