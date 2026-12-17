"""Cross-platform repository and reproduction root path resolution."""

from pathlib import Path
from typing import Union


def resolve_reproduction_root() -> Path:
    """Return the absolute path to `reproduction/` regardless of working directory."""
    # .../reproduction/src/utils/paths.py -> parents[2] == .../reproduction
    return Path(__file__).resolve().parents[2]


def resolve_repo_root() -> Path:
    """Return the standalone release repository root directory."""
    return resolve_reproduction_root()


def to_repo_relative(path: Union[str, Path]) -> str:
    """Convert an absolute or relative path into a POSIX repo-relative string if inside repo."""
    p = Path(path).resolve()
    root = resolve_repo_root().resolve()
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.as_posix()
