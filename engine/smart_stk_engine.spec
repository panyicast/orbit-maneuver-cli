# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 5.13.2 spec for SMART STK 11.6 Win7-compatible calculation engine."""

from pathlib import Path

ENGINE_ROOT = Path(SPECPATH).resolve()
SRC_DIR = ENGINE_ROOT / "src"
ENTRY_SCRIPT = ENGINE_ROOT / "engine_cli.py"

if not ENTRY_SCRIPT.is_file():
    raise SystemExit(f"smart_stk_engine.spec: missing entry script {ENTRY_SCRIPT}")

excludes = [
    "PySide2",
    "PySide6",
    "PyQt5",
    "PyQt6",
    "shiboken2",
    "shiboken6",
    "matplotlib",
    "tkinter",
    "pandas",
    "astropy",
    "PyOpenGL",
    "pyqtgraph",
    "reportlab",
    "pytest",
    "trimesh",
    "pycollada",
    "xarray",
    "pyshtools",
    "pyerfa",
    "pythonnet",
    "clr",
    "clr_loader",
    "PIL",
    "Pillow",
    "IPython",
    "jupyter",
]

hiddenimports = [
    "scipy.optimize",
    "scipy.integrate",
    "scipy.integrate._dop",
    "scipy.special",
    "scipy.linalg",
    "scipy._lib.messagestream",
    "spiceypy",
    "smart.services.stk_ephemeris",
    "smart.services.spice_service",
    "smart.services.thrust_direction",
    "smart.services.design_continuous_thrust_optimizer",
    "smart.services.maneuver_strategy",
    "smart.services.maneuver_strategy.constants",
    "smart.services.maneuver_strategy.config",
    "smart.services.maneuver_strategy.constraints",
    "smart.services.maneuver_strategy.pulse_common",
    "smart.services.maneuver_strategy.ct_common",
    "smart.services.maneuver_strategy.supersync_pulse_planner",
    "smart.services.maneuver_strategy.standard_pulse_planner",
    "smart.services.maneuver_strategy.supersync_continuous_optimizer",
    "smart.services.maneuver_strategy.standard_continuous_optimizer",
    "smart.services.maneuver_strategy.models",
    "smart.services.maneuver_strategy.propagator",
    "smart.services.maneuver_strategy.v51_planner",
    "smart.services.maneuver_strategy.phase_planner",
    "smart.services.maneuver_strategy.q_search",
    "smart.services.maneuver_strategy.low_thrust",
    "smart.services.maneuver_strategy.exporters",
    "smart.services.maneuver_strategy.egm2008_coeffs",
    "smart.services.maneuver_strategy.hpop_force_model",
    "smart.services.maneuver_strategy.hpop_verifier",
    "smart.services.maneuver_strategy.initial_state",
    "smart.services.maneuver_strategy.contingency_replanner",
    "smart.services.maneuver_strategy.monte_carlo",
]

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(SRC_DIR)],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="smart-stk-engine",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="smart-stk-engine",
)
