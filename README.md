# MyWispr

A Whisper Small personalization study for macOS and Linux. Redwood runs CPU inference. Training uses MLX on Apple Silicon with macOS 14 or later, or MLX's CPU backend on x86-64 or ARM64 Linux with glibc 2.35 or later. Run the scripts from the repository root after `uv sync`. The pinned base checkpoint downloads when first needed. [MLX installation requirements](https://ml-explore.github.io/mlx/build/html/install.html)

## Collect

Write one 20–30 second passage per line in a UTF-8 Markdown file, with no blank lines. Use separate files for training and held-out audio.

```sh
uv run mywispr-collect transcripts/training-01.md
```

Press Enter to start and again after reading each line. The next take starts at the same boundary. Type `r` and press Enter to retry the current line. Rerun the command with the same Markdown file to resume. Record `training-02.md` through `training-05.md` and `heldout.md` the same way.

Collection saves `golden.md` and `audio/` in `data/batches/<transcript-name>/`. On Linux, install your distribution's PortAudio runtime if needed. [Sounddevice installation](https://python-sounddevice.readthedocs.io/en/latest/installation.html)

## Transcribe

If you record on a different machine, copy the batch directory to the same project-relative path on the transcription machine. Run this from the project root.

```sh
uv run mywispr-transcribe data/batches/training-01
```

Redwood transcribes the numbered audio files and writes `model.md` and `batch.json` in the batch directory. Line 1 in both transcript files maps to `audio/0001.wav`, line 2 to `audio/0002.wav`, and so on. Empty model predictions occupy a line as `<!-- empty transcript -->`.

## Train

Run SFT and GRPO for each of the five placements. Both commands take the placement and training manifest.

```sh
uv run mywispr-sft encoder-attention data/batches/training-01/batch.json
uv run mywispr-grpo encoder-attention data/batches/training-01/batch.json
```

| Placement | LoRA targets |
| --- | --- |
| `encoder-attention` | Encoder self-attention |
| `decoder-attention` | Decoder self-attention |
| `cross-attention` | Decoder attention over encoder outputs |
| `all-attention` | All three attention groups |
| `all-attention-mlp` | All attention and both stacks' MLP projections |

Each run starts from the same base and makes one shuffled pass with rank 16, batch size 4, learning rate 0.0003, and seed 329. GRPO samples four transcripts per clip and takes two policy updates per batch. The output goes to `data/runs/<training-batch>/<objective>-<placement>/`. It contains the merged checkpoint and `training.json` with run time, peak MLX memory, parameter count, and the adapter's serialized size.

## Evaluate

```sh
uv run mywispr-eval data/batches/heldout/batch.json data/evals/heldout.json data/runs/training-01/*
```

The script scores the baseline once and compares each supplied checkpoint under Redwood. It reports per-clip transcripts, corpus WER, character edits per 100 reference characters, improvements per adapter MB, latency, real-time factor, and peak Redwood worker RSS on macOS and Linux. To measure recurring terms, put one name or phrase per line in `terms.txt` next to the held-out manifest before evaluating.

Run lint and type checking with `uv run task check`.
