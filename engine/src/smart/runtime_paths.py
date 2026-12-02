"""Runtime path resolution shared by the source checkout and the frozen engine."""

from __future__ import annotations

import os
from pathlib import Path
import sys

_PACKAGE_DIR = Path(__file__).resolve().parent
# ``engine/src/smart/runtime_paths.py`` -> parents[1] is ``engine/``.
_DEV_PROJECT_ROOT = _PACKAGE_DIR.parents[1]


def is_frozen() -> bool:
    """Return ``True`` when running from a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def frozen_executable() -> Path | None:
    """Return the packaged executable path, or ``None`` in a source checkout."""
    if not is_frozen():
        return None
    return Path(sys.executable).resolve()


def app_dir() -> Path:
    """Return the writable engine root directory."""
    executable = frozen_executable()
    return executable.parent if executable is not None else _DEV_PROJECT_ROOT


def bundle_dir() -> Path:
    """Return the bundled payload root (``sys._MEIPASS`` when frozen)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return _DEV_PROJECT_ROOT


def repo_root() -> Path:
    """Return the root owning runtime data such as ``data/kernels``."""
    return app_dir()


def package_dir() -> Path:
    """Return the ``smart`` package directory."""
    return _PACKAGE_DIR


def candidate_paths(*parts: str | os.PathLike[str]) -> list[Path]:
    """Return writable-root then bundle-root candidates for a relative resource."""
    seen: set[Path] = set()
    candidates: list[Path] = []
    for base in (app_dir(), bundle_dir()):
        candidate = base.joinpath(*parts).resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        candidates.append(candidate)
    return candidates


def resource_path(*parts: str | os.PathLike[str]) -> Path:
    """Resolve a runtime resource, preferring overrides next to the executable."""
    candidates = candidate_paths(*parts)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]
