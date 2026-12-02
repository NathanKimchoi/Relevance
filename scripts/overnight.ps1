<#
Overnight evaluation with a local Qwen3-8B (Ollama) on Windows.

    powershell -ExecutionPolicy Bypass -File scripts\overnight.ps1
    powershell -ExecutionPolicy Bypass -File scripts\overnight.ps1 -WakeAt 08:00
    powershell -ExecutionPolicy Bypass -File scripts\overnight.ps1 -OutDir eval\results\overnight_2026-12-01_2350   # continue a stopped night

What it does:
  0. Keeps Windows awake while it runs (released when it ends).
  1. Pre-flight: Python, the package, Ollama and the model, internet, power.
  2. Smoke test: one quick check (about 3 judge calls). Watch this part, then go to sleep.
  3. Pass 1: every conjecture in the test set, Qwen thinking OFF, up to 30 theorems judged each.
  4. Pass 2: the same conjectures, thinking ON, 15 theorems each, stopping in time for -WakeAt.
  5. Writes MORNING.md in the output folder: one table comparing both passes, then each
     pass's full metrics.

Every result is saved as soon as it is done. If the laptop restarts, run the same command
with -OutDir <that folder> and it continues where it stopped.
#>
param(
    [string]$WakeAt = "07:30",
    [string]$Model = "qwen3:8b",
    [string]$TestSet = "eval\drafts\first_test_set.json",
    [string]$OllamaUrl = "http://localhost:11434",
    [string]$OutDir = ""
)

$ErrorActionPreference = "Continue"   # native programs write progress to stderr; we check exit codes
Set-Location (Split-Path $PSScriptRoot -Parent)

$env:PYTHONUTF8 = "1"                 # UTF-8 files and console on Windows (theorem text has symbols)
$env:PYTHONPATH = "src"               # works even if the package was not pip-installed
$env:CHECKER_LLM_PROVIDER = "local"
$env:LOCAL_LLM_URL = "$OllamaUrl/v1"
$env:LOCAL_LLM_MODEL = $Model

if (-not $OutDir) { $OutDir = "eval\results\overnight_" + (Get-Date -Format "yyyy-MM-dd_HHmm") }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$LogFile = Join-Path $OutDir "overnight.log"

function Say([string]$Message) {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Message
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding utf8
}

function Stop-Night([string]$Why) {
    Say "STOPPED: $Why"
    [Awake]::SetThreadExecutionState(0x80000000) | Out-Null
    exit 1
}

# ---------------------------------------------------------------- 0. stay awake
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class Awake {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint flags);
}
"@
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no sleep while this window is open (the screen may turn off)
[Awake]::SetThreadExecutionState(0x80000001) | Out-Null
Say "Output folder: $OutDir"
Say "Windows will not sleep while this window is open. Do NOT close the laptop lid unless lid-close is set to 'Do nothing'."

# ---------------------------------------------------------------- 1. pre-flight
Say "Pre-flight checks..."

$py = & python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>&1
if ($LASTEXITCODE -ne 0) { Stop-Night "Python not found. Install Python 3.11+ and tick 'Add to PATH'." }
if ([version]"$py" -lt [version]"3.11") { Stop-Night "Python $py found; 3.11 or newer is needed." }
Say "  Python $py ok"

& python -c "import requests, flask, checker" 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) { Stop-Night "Packages missing. Run:  python -m pip install -e .   (in this folder)" }
Say "  Packages ok"

try { $tags = Invoke-RestMethod -Uri "$OllamaUrl/api/tags" -TimeoutSec 10 }
catch { Stop-Night "Ollama is not answering at $OllamaUrl. Open the Ollama app (or run 'ollama serve')." }
$names = @($tags.models | ForEach-Object { $_.name })
if (-not ($names | Where-Object { $_ -eq $Model -or $_ -eq "$Model`:latest" })) {
    Stop-Night "Model '$Model' is not in Ollama (found: $($names -join ', ')). Run: ollama pull $Model, or pass -Model <name>."
}
Say "  Ollama ok, model $Model present"

foreach ($url in @("https://api.theoremsearch.com/graph/embedding?query=planar%20graph&n_results=1",
                   "https://api.openalex.org/works?per-page=1")) {
    try { Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 30 | Out-Null; Say "  Reached $(([uri]$url).Host)" }
    catch { Say "  WARNING: could not reach $(([uri]$url).Host): $($_.Exception.Message). Runs may come back incomplete." }
}

if (-not (Test-Path ".env")) { Say "  WARNING: no .env file; OPENALEX_EMAIL unset (fine for one night, set it later)." }

$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
if ($battery -and $battery.BatteryStatus -ne 2) { Say "  WARNING: running on battery. Plug the charger in." }
else { Say "  Power ok" }

if (-not (Test-Path $TestSet)) { Stop-Night "Test set not found: $TestSet" }

# ---------------------------------------------------------------- 2. smoke test
Say "Smoke test: one conjecture, 3 theorems judged. The first call loads the model (can take a minute)..."
$t0 = Get-Date
& python -m checker.cli check "Every planar graph is 4-colourable" --max-candidates 3 -v `
    --out (Join-Path $OutDir "smoke.md") 2>&1 | ForEach-Object { Say "    $_" }
$smokeExit = $LASTEXITCODE
$smokeSecs = [int]((Get-Date) - $t0).TotalSeconds
if ($smokeExit -eq 2) { Stop-Night "Smoke test could not start (setup error above)." }
if (Select-String -Path (Join-Path $OutDir "smoke.md") -Pattern "Check failed" -Quiet -ErrorAction SilentlyContinue) {
    Stop-Night "Smoke test says 'Check failed'. Read $OutDir\smoke.md (Problems section)."
}
Say "Smoke test finished in $smokeSecs s (exit $smokeExit; 3 = some part incomplete, worth a look in the morning)."
Say "Rough estimate for pass 1: up to $([int]($smokeSecs * 8 * 31 / 4 / 60)) minutes. You can go to sleep now."

# ---------------------------------------------------------------- helpers
function Invoke-Pass([string]$Name, [string]$Thinking, [int]$MaxCandidates, [double]$MaxMinutes) {
    $jsonl = Join-Path $OutDir "$Name.jsonl"
    if (-not (Test-Path $jsonl)) { New-Item -ItemType File -Path $jsonl | Out-Null }  # resume target
    $env:LOCAL_LLM_THINKING = $Thinking
    $argsList = @("-m", "eval.run_eval", "--files", $TestSet, "--split", "all",
                  "--resume", $jsonl, "--max-candidates", "$MaxCandidates", "--max-llm-calls", "5000")
    if ($MaxMinutes -gt 0) { $argsList += @("--max-minutes", "$MaxMinutes") }
    Say "$Name starting (thinking=$Thinking, max $MaxCandidates theorems each$(if ($MaxMinutes -gt 0) { ", time limit $([int]$MaxMinutes) min" }))"
    $start = Get-Date
    & python @argsList 2>&1 | ForEach-Object { Say "    $_" }
    Say "$Name finished in $([int]((Get-Date) - $start).TotalMinutes) min (exit $LASTEXITCODE)"
}

function Read-Rows([string]$Name) {
    $rows = @{}
    $path = Join-Path $OutDir "$Name.jsonl"
    if (Test-Path $path) {
        Get-Content $path -Encoding utf8 | Where-Object { $_.Trim() } | ForEach-Object {
            $r = $_ | ConvertFrom-Json; $rows[$r.id] = $r
        }
    }
    return $rows
}

# ---------------------------------------------------------------- 3. pass 1
Invoke-Pass -Name "pass1_nothink" -Thinking "0" -MaxCandidates 30 -MaxMinutes 0

# ---------------------------------------------------------------- 4. pass 2
$wake = [datetime]::Today.Add([timespan]::Parse($WakeAt))
if ($wake -lt (Get-Date).AddHours(-12)) { $wake = $wake.AddDays(1) }   # 07:30 means tomorrow morning
if ($wake -lt (Get-Date)) { $wake = $wake.AddDays(1) }
$minutesLeft = ($wake - (Get-Date)).TotalMinutes - 45                     # leave room for the last item
if ($minutesLeft -ge 30) {
    Invoke-Pass -Name "pass2_think" -Thinking "1" -MaxCandidates 15 -MaxMinutes $minutesLeft
} else {
    Say "Skipping pass 2 (thinking on): less than 30 minutes before $WakeAt."
}

# ---------------------------------------------------------------- 5. morning summary
$p1 = Read-Rows "pass1_nothink"
$p2 = Read-Rows "pass2_think"
$items = (Get-Content $TestSet -Raw -Encoding utf8 | ConvertFrom-Json).items
$lines = @("# Overnight run $(Split-Path $OutDir -Leaf)", "",
           "Model: $Model. Test set: $TestSet (expected answers are UNVERIFIED drafts).", "",
           "| Conjecture | Expected | Thinking off | Thinking on | Gold paper found (off / on) |",
           "| --- | --- | --- | --- | --- |")
foreach ($it in $items) {
    $a = $p1[$it.id]; $b = $p2[$it.id]
    $cellA = if ($a) { $a.got_status + $(if ($a.status_correct) { " (right)" } else { " (wrong)" }) } else { "not run" }
    $cellB = if ($b) { $b.got_status + $(if ($b.status_correct) { " (right)" } else { " (wrong)" }) } else { "not run" }
    $goldA = if ($a) { if ($a.gold_found) { "yes" } else { "no" } } else { "-" }
    $goldB = if ($b) { if ($b.gold_found) { "yes" } else { "no" } } else { "-" }
    $lines += "| $($it.id) | $($it.expected_status) | $cellA | $cellB | $goldA / $goldB |"
}
$lines += @("", "Full logs: overnight.log. Per-run metrics follow.", "")
foreach ($n in @("pass1_nothink", "pass2_think")) {
    $md = Join-Path $OutDir "$n.md"
    if (Test-Path $md) { $lines += @("---", "", "## $n", ""); $lines += Get-Content $md -Encoding utf8 }
}
$morning = Join-Path $OutDir "MORNING.md"
Set-Content -Path $morning -Value $lines -Encoding utf8
Say "Done. Open $morning"

[Awake]::SetThreadExecutionState(0x80000000) | Out-Null
