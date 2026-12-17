"""Install as sitecustomize.py only inside the project's virtual environment."""
import os
import sys
from pathlib import Path


def configure_storage():
    root = Path(sys.prefix) / "cache"
    for variable, folder in {
        "TEMP": "tmp",
        "TMP": "tmp",
        "TMPDIR": "tmp",
        "PIP_CACHE_DIR": "pip",
        "TORCH_HOME": "torch",
        "TORCH_EXTENSIONS_DIR": "extensions",
        "CUDA_CACHE_PATH": "cuda",
    }.items():
        path = root / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)


if sys.prefix != sys.base_prefix:
    configure_storage()
