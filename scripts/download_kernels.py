"""On-demand downloader and integrity verifier for large binary SPICE kernels.

Small text kernels (`naif0012.tls`, `pck00011.tpc`, `earth_assoc_itrf93.tf`) are
tracked in Git. Large binary kernels (`de440s.bsp`, `earth_latest_high_prec.bpc`)
are excluded from Git and fetched on demand with integrity checks.

Usage:
    python scripts/download_kernels.py                # Download missing binary kernels
    python scripts/download_kernels.py --all          # Ensure all 5 default SPICE kernels exist
    python scripts/download_kernels.py --force        # Re-download / refresh rolling EOP (.bpc)
    python scripts/download_kernels.py --verify-only  # Verify local kernels without downloading
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
from typing import Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
ENGINE_SRC = ROOT_DIR / "engine" / "src"
DEFAULT_KERNEL_DIR = ROOT_DIR / "engine" / "data" / "kernels"

if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))

from smart.services.spice_service import COMMON_KERNEL_PRESETS, download_kernel_file  # noqa: E402

# Pinned SHA-256 for immutable binary kernels; rolling kernels (e.g. earth_latest_high_prec.bpc)
# are updated frequently by NASA NAIF and verified by DAF/PCK binary header + minimum size.
PINNED_SHA256: dict[str, str] = {
    "de440s.bsp": "c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2",
}

BINARY_HEADER_PREFIXES: dict[str, bytes] = {
    ".bsp": b"DAF/SPK ",
    ".bpc": b"DAF/PCK ",
}

MIN_FILE_BYTES: dict[str, int] = {
    "de440s.bsp": 30_000_000,
    "earth_latest_high_prec.bpc": 1_000_000,
}

BINARY_PRESET_KEYS: tuple[str, ...] = ("de440s_spk", "earth_latest_high_prec_bpc")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_kernel_file(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    size = path.stat().st_size
    min_size = MIN_FILE_BYTES.get(path.name, 1)
    if size < min_size:
        return False, f"file too small ({size} bytes < {min_size} bytes)"

    expected_prefix = BINARY_HEADER_PREFIXES.get(path.suffix.lower())
    if expected_prefix is not None:
        with path.open("rb") as fh:
            header = fh.read(len(expected_prefix))
        if header != expected_prefix:
            return False, f"invalid binary header {header!r} (expected {expected_prefix!r})"

    expected_hash = PINNED_SHA256.get(path.name)
    if expected_hash:
        actual_hash = _sha256_file(path)
        if actual_hash.lower() != expected_hash.lower():
            return False, f"SHA-256 mismatch: got {actual_hash}, expected {expected_hash}"
        return True, f"OK ({size / 1048576:.2f} MiB, SHA-256 verified)"

    return True, f"OK ({size / 1048576:.2f} MiB, header verified)"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify SPICE binary kernels.")
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_KERNEL_DIR,
        help=f"Target kernel directory (default: {DEFAULT_KERNEL_DIR})",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Ensure all 5 default SPICE kernels (text + binary) exist.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download existing files (useful to refresh rolling earth_latest_high_prec.bpc).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing files without downloading.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="HTTP download timeout in seconds (default: 180).",
    )
    args = parser.parse_args(argv)

    dest_dir = args.dest.expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    presets = [
        p for p in COMMON_KERNEL_PRESETS
        if args.all or p.key in BINARY_PRESET_KEYS
    ]

    all_ok = True
    for preset in presets:
        target = dest_dir / preset.filename
        if args.verify_only:
            ok, msg = verify_kernel_file(target)
            print(f"[{'PASS' if ok else 'FAIL'}] {preset.filename}: {msg}")
            if not ok:
                all_ok = False
            continue

        if target.is_file() and not args.force:
            ok, msg = verify_kernel_file(target)
            if ok:
                print(f"[SKIP] {preset.filename}: already present ({msg})")
                continue
            print(f"[REPAIR] {preset.filename}: {msg}; re-downloading...")

        print(f"[DOWNLOAD] {preset.filename} <- {preset.url}")
        downloaded = download_kernel_file(
            preset.url,
            dest_dir,
            filename=preset.filename,
            overwrite=True,
            timeout_s=args.timeout,
        )
        ok, msg = verify_kernel_file(downloaded)
        print(f"[{'PASS' if ok else 'FAIL'}] {preset.filename}: {msg}")
        if not ok:
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
