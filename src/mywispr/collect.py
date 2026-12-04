"""Record numbered WAV clips by prompting the speaker with each transcript line."""

import sys
from collections.abc import Buffer
from contextlib import closing
from pathlib import Path
from threading import Lock

from .dataset import numbered_audio, prepare_batch, write_wav

type Take = tuple[Path, str]

MIN_SECONDS = 15
MAX_SECONDS = 30


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] == "--help":
        raise SystemExit("Usage: collect <markdown-file>")
    collect(Path(sys.argv[1]))


def collect(transcript: Path) -> None:
    directory, lines = prepare_batch(transcript)
    audio_dir = directory / "audio"

    takes = [
        (audio_dir / f"{number:04}.wav", line)
        for number, line in enumerate(lines, start=1)
    ]
    missing = [take for take in takes if not take[0].is_file()]
    if missing:
        print(f"{directory} has {len(takes) - len(missing)} of {len(takes)} clips.")
        capture(missing)

    numbered_audio(audio_dir, len(lines))
    print(f"Saved {len(lines)} clips in {directory}.")


def capture(
    takes: list[Take], min_seconds: int = MIN_SECONDS, max_seconds: int = MAX_SECONDS
) -> None:
    import sounddevice  # type: ignore[import-untyped]

    lock = Lock()
    pcm = bytearray()
    frames_captured = 0
    dropped_samples = False
    max_frames = 0

    def receive(data: Buffer, frames: int, time: object, status: object) -> None:
        nonlocal frames_captured, dropped_samples
        with lock:
            frames_captured += frames
            dropped_samples |= bool(status)
            if frames_captured <= max_frames:
                pcm.extend(bytes(data))

    def cut() -> tuple[bytearray, int, bool]:
        nonlocal pcm, frames_captured, dropped_samples
        with lock:
            take = pcm, frames_captured, dropped_samples
            pcm = bytearray()
            frames_captured = 0
            dropped_samples = False
        return take

    first_path, first_line = takes[0]
    print(f"\n\nLine {first_path.stem}\n{first_line}")
    input("Press Enter to start recording. ")
    try:
        with closing(
            sounddevice.RawInputStream(channels=1, dtype="int16", callback=receive)
        ) as stream:
            rate = round(float(stream.samplerate))
            max_frames = max_seconds * rate
            stream.start()
            for index, (path, line) in enumerate(takes):
                if index:
                    print(f"\n\nLine {path.stem}\n{line}")
                while True:
                    command = input(
                        "Enter to mark the end of this line, or r then Enter to retry. "
                    )
                    while command.strip().lower() not in {"", "r"}:
                        command = input("Press Enter, or type r then Enter to retry. ")
                    audio, frames, dropped = cut()
                    if not stream.active:
                        raise RuntimeError("The microphone stream stopped.")
                    seconds = frames / rate
                    if command.strip():
                        print("Take discarded.")
                    elif dropped:
                        print("The microphone dropped samples.")
                    elif not min_seconds <= seconds <= max_seconds:
                        print(
                            f"Recorded {seconds:.2f}s. Take must be {min_seconds}–{max_seconds}s."
                        )
                    else:
                        write_wav(path, audio, rate)
                        break
                    input("Press Enter to start this line again. ")
                    cut()
    except sounddevice.PortAudioError as error:
        raise RuntimeError(f"Microphone error: {error}") from error
