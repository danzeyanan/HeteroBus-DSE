param(
    [string]$BuildDir = "C:\hb_build",
    [string]$Python = "",
    [switch]$ForceBuild,
    [switch]$NoDev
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
    Write-Host "[setup] $Label"
    $global:LASTEXITCODE = 0
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed ($Label) with exit code $LASTEXITCODE"
    }
}

function Resolve-PythonSpec {
    param([string]$Requested)
    $candidates = @()
    if ($Requested -ne "") {
        $candidates += ,@($Requested)
    }
    $candidates += ,@("python")
    $candidates += ,@("py", "-3")
    $candidates += ,@("python3")

    foreach ($spec in $candidates) {
        $exe = $spec[0]
        $prefixArgs = @()
        if ($spec.Length -gt 1) {
            $prefixArgs = $spec[1..($spec.Length - 1)]
        }
        $cmd = Get-Command $exe -ErrorAction SilentlyContinue
        if ($null -eq $cmd) {
            continue
        }
        try {
            $global:LASTEXITCODE = 0
            & $cmd.Source @prefixArgs -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" 2>$null
            if ($LASTEXITCODE -eq 0) {
                return @{ Exe = $cmd.Source; Args = $prefixArgs }
            }
        } catch {
            continue
        }
    }
    throw "Python >= 3.11 not found. Install Python 3.11+ or pass -Python <path>."
}

function Import-MsvcEnvironment {
    if ($null -ne (Get-Command "cl.exe" -ErrorAction SilentlyContinue)) {
        return
    }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "cl.exe not on PATH and vswhere.exe not found. Install Visual Studio 2022 Build Tools (Desktop development with C++)."
    }
    $vsPath = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
    if ([string]::IsNullOrWhiteSpace($vsPath)) {
        throw "No Visual Studio installation with MSVC x64 C++ tools found."
    }
    $vsDevCmd = Join-Path $vsPath "Common7\Tools\VsDevCmd.bat"
    if (-not (Test-Path $vsDevCmd)) {
        throw "VsDevCmd.bat not found at $vsDevCmd"
    }
    Write-Host "[setup] Loading MSVC x64 environment from $vsDevCmd"
    $envDump = & cmd.exe /d /s /c "`"$vsDevCmd`" -arch=amd64 -host_arch=amd64 >nul && set"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to initialize MSVC environment via VsDevCmd.bat"
    }
    foreach ($line in $envDump) {
        $eq = $line.IndexOf("=")
        if ($eq -gt 0) {
            $name = $line.Substring(0, $eq)
            $val = $line.Substring($eq + 1)
            [System.Environment]::SetEnvironmentVariable($name, $val, "Process")
        }
    }
    if ($null -eq (Get-Command "cl.exe" -ErrorAction SilentlyContinue)) {
        throw "MSVC environment loaded, but cl.exe is still unavailable."
    }
}

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvDir = Join-Path $RootDir ".venv"
$VenvScripts = Join-Path $VenvDir "Scripts"
$VenvPython = Join-Path $VenvScripts "python.exe"
$BinDir = Join-Path $RootDir "bin"
$WorkerExe = Join-Path $BinDir "heterobus_sc_worker.exe"
$CliExe = Join-Path $BinDir "heterobus_sc_cli.exe"
$TestsExe = Join-Path $BinDir "heterobus_tests.exe"

Write-Host "[setup] Project root : $RootDir"
Write-Host "[setup] Build dir    : $BuildDir"

if (-not (Test-Path $VenvPython)) {
    $pySpec = Resolve-PythonSpec -Requested $Python
    $pyExe = $pySpec.Exe
    $pyArgs = $pySpec.Args
    Invoke-Checked -Label "Creating virtual environment (.venv)" -Command {
        & $pyExe @pyArgs -m venv $VenvDir
    }
}

$env:PATH = "$VenvScripts;$env:PATH"

Push-Location $RootDir
try {
    Invoke-Checked -Label "Upgrading pip in .venv" -Command {
        & $VenvPython -m pip install --upgrade pip
    }

    $installTarget = if ($NoDev) { "." } else { ".[dev]" }
    # Use non-editable install on Windows: setuptools' editable .pth writer uses locale encoding (e.g. cp1252),
    # which raises UnicodeEncodeError when the repository path contains non-ASCII characters.
    Invoke-Checked -Label "Installing CPU PyTorch + HeteroBus-DSE ($installTarget)" -Command {
        & $VenvPython -m pip install --extra-index-url https://download.pytorch.org/whl/cpu $installTarget
    }

    $hasPrebuilt = (Test-Path $WorkerExe) -and (Test-Path $CliExe) -and (Test-Path $TestsExe)
    if ($hasPrebuilt -and (-not $ForceBuild)) {
        Write-Host "[setup] Reusing existing prebuilt binaries in $BinDir (pass -ForceBuild to rebuild)."
    } else {
        if ($null -eq (Get-Command "cmake.exe" -ErrorAction SilentlyContinue) -and $null -eq (Get-Command "cmake" -ErrorAction SilentlyContinue)) {
            throw "CMake not found on PATH. Install CMake >= 3.20 or place prebuilt *.exe files in $BinDir."
        }
        Import-MsvcEnvironment
        if ($null -eq (Get-Command "ninja.exe" -ErrorAction SilentlyContinue) -and $null -eq (Get-Command "ninja" -ErrorAction SilentlyContinue)) {
            Invoke-Checked -Label "Installing Ninja into .venv" -Command {
                & $VenvPython -m pip install ninja
            }
        }
        if (-not (Test-Path $BuildDir)) {
            New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
        }
        Invoke-Checked -Label "Configuring C++ SystemC 3.0.1 Release (MSVC Static WinFiber) in $BuildDir" -Command {
            cmake -S $RootDir -B $BuildDir -G Ninja `
                -DCMAKE_BUILD_TYPE=Release `
                -DHETEROBUS_ENABLE_ASAN=OFF `
                -DHETEROBUS_FETCH_DEPS=ON
        }
        Invoke-Checked -Label "Building C++ targets in $BuildDir" -Command {
            cmake --build $BuildDir --parallel
        }
        New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
        foreach ($exeName in @("heterobus_sc_worker.exe", "heterobus_sc_cli.exe", "heterobus_tests.exe")) {
            $srcExe = Join-Path $BuildDir $exeName
            if (-not (Test-Path $srcExe)) {
                throw "Expected built binary not found: $srcExe"
            }
            Copy-Item -Force $srcExe (Join-Path $BinDir $exeName)
        }
        Write-Host "[setup] Copied built binaries to $BinDir"
    }
} finally {
    Pop-Location
}

Write-Host "[setup] Windows environment ready."
