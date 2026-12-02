[CmdletBinding()]
param(
    [switch]$SkipTests,
    [switch]$SkipSpiceKernels
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptsDir = $PSScriptRoot
$PluginRoot = (Resolve-Path (Join-Path $ScriptsDir "..")).Path
$EngineDir = Join-Path $PluginRoot "engine"
$SpecPath = Join-Path $EngineDir "smart_stk_engine.spec"
$DistRoot = Join-Path $PluginRoot "dist\SmartStk11Plugin"
$EngineDist = Join-Path $DistRoot "engine"

$VenvPython = Join-Path $PluginRoot ".venv\Scripts\python.exe"
$PyInstaller = Join-Path $PluginRoot ".venv\Scripts\pyinstaller.exe"
$Pytest = Join-Path $PluginRoot ".venv\Scripts\pytest.exe"

if (-not (Test-Path $VenvPython)) { throw "Python 3.8 venv not found: $VenvPython" }

$pyVer = (& $VenvPython --version) 2>&1
Write-Host "Using Python: $pyVer ($VenvPython)" -ForegroundColor Cyan
if ($pyVer -notmatch "3\.8\.") {
    throw "Win7 engine requires Python 3.8.x, got: $pyVer"
}

if (-not $SkipTests) {
    Write-Host "=== Running Python Engine Unit & F4 Regression Tests ===" -ForegroundColor Cyan
    & $VenvPython -m pytest (Join-Path $EngineDir "tests") -v
    if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }
}

Write-Host "=== Building PyInstaller 5.13.2 onedir engine ===" -ForegroundColor Cyan
$pyWork = Join-Path $EngineDir "build"
$pyDist = Join-Path $EngineDir "dist"
if (Test-Path $pyWork) { Remove-Item $pyWork -Recurse -Force }
if (Test-Path $pyDist) { Remove-Item $pyDist -Recurse -Force }

& $VenvPython -m PyInstaller --noconfirm --clean --distpath $pyDist --workpath $pyWork $SpecPath
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed with exit code $LASTEXITCODE" }

$builtFolder = Join-Path $pyDist "smart-stk-engine"
if (-not (Test-Path (Join-Path $builtFolder "smart-stk-engine.exe"))) {
    throw "Missing smart-stk-engine.exe in $builtFolder"
}

if (Test-Path $EngineDist) { Remove-Item $EngineDist -Recurse -Force }
New-Item -ItemType Directory -Force -Path $EngineDist | Out-Null
Copy-Item (Join-Path $builtFolder "*") $EngineDist -Recurse -Force

if (-not $SkipSpiceKernels) {
    $kernelSrc = Join-Path $EngineDir "data\kernels"
    $kernelDst = Join-Path $EngineDist "data\kernels"
    New-Item -ItemType Directory -Force -Path $kernelDst | Out-Null
    Copy-Item (Join-Path $kernelSrc "*") $kernelDst -Force
    Write-Host "Copied SPICE kernels to $kernelDst"
}

$presetSrc = Join-Path $PluginRoot "presets\F4"
$presetDst = Join-Path $DistRoot "presets\F4"
New-Item -ItemType Directory -Force -Path $presetDst | Out-Null
Copy-Item (Join-Path $presetSrc "*") $presetDst -Force

Write-Host "=== Running Frozen Smoke Test (No PYTHONPATH, Chinese CWD) ===" -ForegroundColor Cyan
$frozenExe = Join-Path $EngineDist "smart-stk-engine.exe"
$smokeCwd = Join-Path $env:TEMP ("smart_stk_" + [char]0x6d4b + [char]0x8bd5 + [char]0x4e2d + [char]0x6587 + [char]0x8def + [char]0x5f84)
$smokeOut = Join-Path $smokeCwd "out"
if (Test-Path $smokeCwd) { Remove-Item $smokeCwd -Recurse -Force }
New-Item -ItemType Directory -Force -Path $smokeOut | Out-Null

$prevPyPath = $env:PYTHONPATH
$prevPyHome = $env:PYTHONHOME
$env:PYTHONPATH = ""
$env:PYTHONHOME = ""
Push-Location $smokeCwd
try {
    function Invoke-Frozen {
        param([string]$Cmd, [hashtable]$PayloadObj)
        $reqPath = Join-Path $smokeCwd ("req_" + $Cmd + ".json")
        $json = @{ command = $Cmd; payload = $PayloadObj } | ConvertTo-Json -Depth 20 -Compress
        [System.IO.File]::WriteAllText($reqPath, $json, [System.Text.UTF8Encoding]::new($false))
        $lines = & $frozenExe --request-file $reqPath
        if ($LASTEXITCODE -ne 0) { throw "Frozen command '$Cmd' exited with code $LASTEXITCODE" }
        $resultLine = $lines | Where-Object { $_ -match '"type":\s*"result"' } | Select-Object -Last 1
        if (-not $resultLine) { throw "No result NDJSON line from frozen '$Cmd'" }
        $parsed = $resultLine | ConvertFrom-Json
        if (-not $parsed.ok) { throw "Frozen command '$Cmd' returned ok=false: $($parsed.error)" }
        return $parsed.data
    }

    $health = Invoke-Frozen "health" @{}
    if (-not $health.frozen) { throw "Expected health.frozen=true" }
    if (-not $SkipSpiceKernels -and $health.spice_kernels_found.Count -lt 5) {
        throw "Expected 5 SPICE kernels in frozen build, found $($health.spice_kernels_found.Count)"
    }
    Write-Host "[SMOKE PASS] health (Python $($health.python_version), frozen=$($health.frozen), kernels=$($health.spice_kernels_found.Count))" -ForegroundColor Green

    $defs = Invoke-Frozen "defaults" @{}
    if (-not $defs.f4_preset) { throw "Expected defaults.f4_preset" }
    $f4Cfg = $defs.f4_preset.design_maneuver_strategy
    $f4Cfg.apsis.pattern_mode = "user"
    $f4Cfg.hard_constraint_planner.q_AA_user = @(3, 3, 2)
    $f4Cfg.hard_constraint_planner.q_AP_user = 0
    $f4Cfg.continuous_thrust_optimizer.time_window_min = 6.0
    $f4Cfg.continuous_thrust_optimizer.yaw_window_deg = 2.0
    $f4Cfg.continuous_thrust_optimizer.coarse_time_step_s = 300.0
    $f4Cfg.continuous_thrust_optimizer.final_integration_step_s = 30.0

    $plan = Invoke-Frozen "maneuver_plan" @{ config = $f4Cfg }
    if ($plan.burns.Count -ne 5) { throw "Expected 5 burns, got $($plan.burns.Count)" }
    Write-Host "[SMOKE PASS] maneuver_plan (burns=$($plan.burns.Count))" -ForegroundColor Green

    $opt = Invoke-Frozen "maneuver_optimize" @{ plan_result = $plan; output_dir = $smokeOut; satellite_name = "F4_Frozen"; export_xlsx = $false }
    if (-not (Test-Path $opt.artifacts.ephemeris_path)) { throw "Missing .e ephemeris" }
    $ephemHeader = (Get-Content $opt.artifacts.ephemeris_path -TotalCount 10) -join "`n"
    if ($ephemHeader -notmatch "stk\.v\.11\.0") { throw "Invalid .e header" }
    Write-Host "[SMOKE PASS] maneuver_optimize (.e=$($opt.artifacts.ephemeris_path))" -ForegroundColor Green

    $lw = Invoke-Frozen "launch_window" @{
        orbit_history_csv = $opt.artifacts.orbit_history_csv
        maneuver_strategy = $opt.maneuver_strategy
        launch_window_config = $defs.f4_preset.launch_window
        output_dir = $smokeOut
    }
    if ($lw.windows.Count -ne 4) { throw "Expected 4 F4 windows, got $($lw.windows.Count)" }
    Write-Host "[SMOKE PASS] launch_window (windows=$($lw.windows.Count), samples=$($lw.samples_count))" -ForegroundColor Green

    $shifted = Invoke-Frozen "export_ephemeris" @{
        orbit_history_csv = $opt.artifacts.orbit_history_csv
        scenario_epoch_utc = $lw.windows[0].t0_start_utc
        output_path = (Join-Path $smokeOut "win1.e")
    }
    if (-not (Test-Path $shifted.ephemeris_path)) { throw "Missing shifted win1.e" }
    Write-Host "[SMOKE PASS] export_ephemeris (epoch=$($shifted.scenario_epoch_utc))" -ForegroundColor Green
}
finally {
    Pop-Location
    $env:PYTHONPATH = $prevPyPath
    $env:PYTHONHOME = $prevPyHome
    if (Test-Path $smokeCwd) { Remove-Item $smokeCwd -Recurse -Force -ErrorAction SilentlyContinue }
}

$totalBytes = (Get-ChildItem $EngineDist -Recurse -File | Measure-Object -Property Length -Sum).Sum
Write-Host ("=== Engine Build Complete: {0:N1} MB in $EngineDist ===" -f ($totalBytes / 1MB)) -ForegroundColor Cyan
