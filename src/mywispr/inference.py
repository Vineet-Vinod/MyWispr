import hashlib
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

REDWOOD_VERSION = version("redwood-trillim")
BULK_WORKERS = 16
MODEL_DIR = Path("data/models/whisper-small")
CHECKPOINT = MODEL_DIR / "checkpoint"
RDL = MODEL_DIR / "whisper.rdl"
BASELINE = MODEL_DIR / f"compiled-{REDWOOD_VERSION}"

_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
_HF_URL = f"https://huggingface.co/openai/whisper-small/resolve/{_REVISION}"
PROCESSOR_FILES = (
    "added_tokens.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "normalizer.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def download(url: str, path: Path, sha256: str | None = None) -> None:
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            request = Request(url, headers={"User-Agent": "MyWispr/0.1"})
            with urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, temporary)
            temporary.close()
            if sha256 is not None:
                verify_digest(pending, sha256)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def verify_digest(path: Path, expected: str) -> None:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def compiled_checkpoint(checkpoint: Path, output: Path = BASELINE) -> Path:
    if (output / "executable.json").is_file():
        return output
    download(
        "https://trillim.com/rdl/whisper.rdl",
        RDL,
        "5e040f42f88f282cd5f67a12dded0859f83fab81ef3fa00a90b280edc3b0b3d6",
    )
    return compile_model(RDL, checkpoint, output)


def compile_model(rdl: Path, checkpoint: Path, output: Path) -> Path:
    if (output / "executable.json").is_file():
        return output
    subprocess.run(
        [
            str(Path(sys.executable).with_name("redwood")),
            "compile",
            str(rdl.resolve()),
            f"checkpoint={checkpoint.resolve()}",
            "--output",
            str(output.resolve()),
        ],
        cwd=rdl.resolve().parent,
        check=True,
    )
    return output


def base_checkpoint() -> Path:
    for name in PROCESSOR_FILES:
        download(f"{_HF_URL}/{name}", CHECKPOINT / name)
    download(
        f"{_HF_URL}/model.safetensors?download=true",
        CHECKPOINT / "model.safetensors",
        "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
    )
    return CHECKPOINT
