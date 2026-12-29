<#
.SYNOPSIS
    Convenience PowerShell launcher for the SAS vs. MAS Replication project.

.DESCRIPTION
    Always uses the project's local virtual environment (.\.venv\Scripts\python.exe)
    so you don't need to manually activate the environment before running commands.

.EXAMPLE
    .\run.ps1 test
    .\run.ps1 check-ollama
    .\run.ps1 eval -Agent s0 -Split val -Limit 3
    .\run.ps1 eval -Agent s0 -Split val -Budget 1x
    .\run.ps1 summarize -LogPath logs\s0_val_1x.jsonl
#>

[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("test", "check-ollama", "eval", "summarize", "inspect", "track-d", "analyze", "help")]
    [string]$Action = "help",

    [string]$Agent = "s0",
    [ValidateSet("train", "val", "test")]
    [string]$Split = "val",
    [ValidateSet("1x", "2x", "4x")]
    [string]$Budget = "1x",
    [string]$Model = "qwen2.5:7b",
    [double]$Temperature = 0.0,
    [int]$Limit = 0,
    [switch]$NoShadowPricing,
    [switch]$SaveTraces,
    [string]$Output = "",
    [string]$LogPath = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe. Run: python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements.txt"
    exit 1
}

Push-Location $ProjectRoot
try {
    switch ($Action) {
        "test" {
            Write-Host "Running pytest suite..." -ForegroundColor Cyan
            & $PythonExe -m pytest -v
            exit $LASTEXITCODE
        }

        "check-ollama" {
            Write-Host "Running live Ollama smoke test ($Model)..." -ForegroundColor Cyan
            & $PythonExe (Join-Path $ProjectRoot "scripts\check_ollama.py")
            exit $LASTEXITCODE
        }

        "eval" {
            $evalArgs = @(
                (Join-Path $ProjectRoot "scripts\run_eval.py"),
                "--agent", $Agent,
                "--split", $Split,
                "--budget", $Budget,
                "--model", $Model,
                "--temperature", $Temperature
            )
            if (-not $NoShadowPricing) {
                $evalArgs += "--shadow-pricing"
            }
            if ($SaveTraces) {
                $evalArgs += "--save-traces"
            }
            if ($Limit -gt 0) {
                $evalArgs += @("--limit", $Limit)
            }
            if ($Output -ne "") {
                $evalArgs += @("--output", $Output)
            }

            Write-Host "Running evaluation: agent=$Agent split=$Split budget=$Budget model=$Model" -ForegroundColor Cyan
            & $PythonExe @evalArgs
            exit $LASTEXITCODE
        }

        "summarize" {
            if ($LogPath -eq "") {
                $logsDir = Join-Path $ProjectRoot "logs"
                if (Test-Path $logsDir) {
                    $files = Get-ChildItem -Path $logsDir -Filter "*.jsonl" | ForEach-Object { $_.FullName }
                    if ($files.Count -eq 0) {
                        Write-Host "No .jsonl log files found in $logsDir." -ForegroundColor Yellow
                        exit 0
                    }
                    & $PythonExe (Join-Path $ProjectRoot "scripts\summarize_logs.py") @files
                    exit $LASTEXITCODE
                } else {
                    Write-Host "No logs directory found yet. Run an evaluation first." -ForegroundColor Yellow
                    exit 0
                }
            } else {
                & $PythonExe (Join-Path $ProjectRoot "scripts\summarize_logs.py") $LogPath
                exit $LASTEXITCODE
            }
        }

        "inspect" {
            if ($LogPath -eq "") {
                $LogPath = Join-Path $ProjectRoot "logs\s0_train_1x_traces.jsonl"
            }
            & $PythonExe (Join-Path $ProjectRoot "scripts\inspect_failures.py") $LogPath
            exit $LASTEXITCODE
        }

        "track-d" {
            Write-Host "Running interleaved Track D frozen evaluation on test split..." -ForegroundColor Cyan
            & $PythonExe (Join-Path $ProjectRoot "scripts\run_track_d.py")
            exit $LASTEXITCODE
        }

        "analyze" {
            Write-Host "Generating Track D paired bootstrap & Pareto report..." -ForegroundColor Cyan
            & $PythonExe (Join-Path $ProjectRoot "scripts\analyze_track_d.py")
            exit $LASTEXITCODE
        }

        "help" {
            Write-Host @"
SAS vs. MAS Replication Runner (run.ps1)
========================================
Usage:
  .\run.ps1 test
      Run all unit & integration tests (offline).

  .\run.ps1 check-ollama
      Verify live Ollama + SharedExecutionHarness + CorpusEnvironment.

  .\run.ps1 eval [-Agent s0] [-Split val] [-Budget 1x] [-Limit 3] [-Model qwen2.5:7b]
      Run an agent on a dataset split with shadow pricing enabled by default.
      Pass -NoShadowPricing to disable shadow USD rates.

  .\run.ps1 summarize [-LogPath logs\s0_val_1x.jsonl]
      Print aggregated metrics (EM, F1, cost, p50/p90 latency, cache hit rate).
      Omit -LogPath to summarize all logs in .\logs\.

Note: If PowerShell blocks .ps1 scripts, run:
  powershell -ExecutionPolicy Bypass -File .\run.ps1 test
"@
        }
    }
}
finally {
    Pop-Location
}
