"""Prepare stable output directories with explicit reuse policy."""
from pathlib import Path


def create_run_directory(output: Path, *, reuse: bool = False) -> Path:
    output = output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=reuse)
    except FileExistsError:
        raise FileExistsError(f"Output already exists: {output}. Choose a new --output directory.") from None
    return output
