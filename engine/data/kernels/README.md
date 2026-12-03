# SPICE Kernels Directory

Small ASCII/text kernels are tracked directly in Git:

- `naif0012.tls` — Leap seconds kernel (LSK)
- `pck00011.tpc` — Planetary constants kernel (PCK)
- `earth_assoc_itrf93.tf` — High-precision Earth frame association (FK)

Large binary kernels are **excluded from Git** (`*.bsp`, `*.bpc`, `*.bc` in `.gitignore`) to keep repository clone size small (~1 MB) and avoid history bloat from rolling EOP updates:

- `de440s.bsp` (~31.2 MiB) — JPL DE440s planetary ephemeris (SHA-256 verified)
- `earth_latest_high_prec.bpc` (~4.8 MiB) — Rolling high-precision ITRF93 Earth orientation kernel

## On-Demand Download & Verification

Run from the repository root after cloning:

```bash
python scripts/download_kernels.py
```

Options:

- `python scripts/download_kernels.py --all` — Ensure all 5 default kernels exist
- `python scripts/download_kernels.py --force` — Refresh rolling `earth_latest_high_prec.bpc`
- `python scripts/download_kernels.py --verify-only` — Verify local binary kernels (SHA-256 / DAF header)
