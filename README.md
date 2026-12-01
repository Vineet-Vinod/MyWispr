# MyWispr

A Whisper Small personalization study for macOS and Linux. Redwood runs CPU inference. Run the scripts from the repository root after `uv sync`. The pinned base checkpoint downloads when first needed.

## Collect

Write one 20–30 second passage per line in a UTF-8 Markdown file, with no blank lines. Use separate files for training and held-out audio.

```sh
uv run mywispr-collect data/scripts/training.md
uv run mywispr-collect data/scripts/holdout.md
```

Press Enter to start and again after reading each line. The next take starts at the same boundary. Type `r` and press Enter to retry the current line. Rerun the command with the same Markdown file to resume. Once all clips are recorded, Redwood transcribes the batch.

The output is `data/batches/<transcript-name>/batch.json`. It points to `golden.md`, `model.md`, and `audio/`. Line 1 in each Markdown file maps to `audio/0001.wav`, line 2 to `audio/0002.wav`, and so on. Empty model predictions occupy a line as `<!-- empty transcript -->`. On Linux, install your distribution's PortAudio runtime if needed. [Sounddevice installation](https://python-sounddevice.readthedocs.io/en/latest/installation.html)

Run lint and type checking with `uv run task check`.
