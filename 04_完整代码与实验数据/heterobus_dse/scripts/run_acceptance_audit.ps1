param(
    [string]$BuildDir = "C:\hb_build",
    [switch]$SkipSetup
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:SYSTEMC_DISABLE_COPYRIGHT_MESSAGE = "1"

try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
} catch {
    # Ignore console encoding errors in redirected/non-interactive hosts.
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][scriptblock]$Command
    )
    Write-Host "=== $Label ==="
    $global:LASTEXITCODE = 0
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Audit step failed ($Label) with exit code $LASTEXITCODE"
    }
}

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvDir = Join-Path $RootDir ".venv"
$VenvScripts = Join-Path $VenvDir "Scripts"
$VenvPython = Join-Path $VenvScripts "python.exe"
$HeterobusExe = Join-Path $VenvScripts "heterobus.exe"
$BinTestsExe = Join-Path $RootDir "bin\heterobus_tests.exe"
$WorkerExe = Join-Path $RootDir "bin\heterobus_sc_worker.exe"

if ((-not $SkipSetup) -and ((-not (Test-Path $VenvPython)) -or (-not (Test-Path $WorkerExe)))) {
    $setupScript = Join-Path $PSScriptRoot "setup_windows.ps1"
    & $setupScript -BuildDir $BuildDir
}

if (-not (Test-Path $VenvPython)) {
    throw "Missing .venv Python at $VenvPython. Run scripts\setup_windows.ps1 first."
}

$env:PATH = "$VenvScripts;$env:PATH"

Push-Location $RootDir
try {
    $ctestFile = Join-Path $BuildDir "CTestTestfile.cmake"
    $ctestCmd = Get-Command "ctest" -ErrorAction SilentlyContinue
    if ((Test-Path $ctestFile) -and ($null -ne $ctestCmd)) {
        Invoke-Checked -Label "[1/5] Running C++ GTest suite via CTest ($BuildDir)" -Command {
            ctest --test-dir $BuildDir --output-on-failure
        }
    } elseif (Test-Path $BinTestsExe) {
        Invoke-Checked -Label "[1/5] Running prebuilt C++ GTest binary ($BinTestsExe)" -Command {
            & $BinTestsExe
        }
    } else {
        throw "Neither CTest build dir ($BuildDir) nor prebuilt $BinTestsExe found."
    }

    Invoke-Checked -Label "[2/5] Running Ruff Lint Gate" -Command {
        & $VenvPython -m ruff check python/ tests/ tools/ scripts/
    }

    Invoke-Checked -Label "[3/5] Running Mypy Strict Type-Check Gate" -Command {
        & $VenvPython -m mypy --strict python/heterobus/
    }

    Invoke-Checked -Label "[4/5] Running Pytest Suite" -Command {
        & $VenvPython -m pytest tests/ -v --tb=short
    }

    Invoke-Checked -Label "[5/5] Running Fabrication/Claims Gates & heterobus doctor" -Command {
        & $VenvPython tools/forbid_fabrication.py
        if ($LASTEXITCODE -ne 0) { return }
        & $VenvPython tools/check_claims.py
        if ($LASTEXITCODE -ne 0) { return }
        & $VenvPython -O tools/check_claims.py
        if ($LASTEXITCODE -ne 0) { return }
        & $VenvPython -m heterobus.cli doctor
        if ($LASTEXITCODE -ne 0) { return }
        if (Test-Path $HeterobusExe) {
            & $HeterobusExe doctor
        }
    }
} finally {
    Pop-Location
}

Write-Host "=== ALL WINDOWS ACCEPTANCE AUDIT GATES PASSED (EXIT 0) ==="
