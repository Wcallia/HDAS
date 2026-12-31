# Recompute the exploratory 2x2 grid round (Windows / PowerShell).
# The frozen CONFIG_MATRIX.json is read-only here; nothing in it is regenerated
# except by an explicit -Freeze switch (which must run BEFORE training).
#
# GPU note: one training process needs ~3.5 GB VRAM. On a 16 GB card sharing the
# display, at most 2 train concurrently (4 concurrent -> CUDA OOM, observed).
param(
    [int[]]$Seeds = @(1, 2, 3, 4),
    [int]$TrainWorkers = 2,
    [int]$EvalWorkers = 4,
    [string]$Device = "cpu",
    [switch]$Freeze,
    [switch]$SkipTrain,
    [switch]$SkipEval
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Doc = Join-Path $Root "docs\grid_20261121"
$Python = "D:\python\python.exe"
if (-not (Test-Path $Python)) { $Python = (Get-Command python).Source }

$env:PYTHONPATH = "$Root;$Root\tools;E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Lib\site-packages"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:P1_SKIP_ROLLOUT_DUMP = "1"
$env:HDAS_T178U_SKIP_VISUAL_RENDER = "1"

Set-Location $Root

if ($Freeze) {
    & $Python "$Doc\freeze_configs.py"
    if ($LASTEXITCODE -ne 0) { throw "freeze failed" }
}

# validation traces (frozen after freezee; skip if present)
foreach ($pair in @(@("n8", "8"), @("n20", "20"))) {
    $dir = Join-Path $Doc "traces\$($pair[0])\settingC_28001-28040"
    if (-not (Test-Path (Join-Path $dir "manifest.json"))) {
        & $Python "tools\generate_workflow_traces.py" --preset settingC `
            --seed_start 28001 --seed_end 28040 --deadline_slack 10 `
            --dag_num_tasks $pair[1] --dag_ratio 10 `
            --out_root (Join-Path $Doc "traces\$($pair[0])")
        if ($LASTEXITCODE -ne 0) { throw "trace generation failed for $($pair[0])" }
    }
}

if (-not $SkipTrain) {
    for ($i = 0; $i -lt $Seeds.Count; $i += $TrainWorkers) {
        $end = [Math]::Min($i + $TrainWorkers - 1, $Seeds.Count - 1)
        $jobs = @()
        foreach ($seed in $Seeds[$i..$end]) {
            $out = Join-Path $Doc "runs\U_s$seed"
            if (Test-Path (Join-Path $out "complete.json")) { Write-Host "SKIP trained seed $seed"; continue }
            $jobs += Start-Process -FilePath $Python -PassThru -NoNewWindow `
                -WorkingDirectory $Root `
                -ArgumentList @("docs\grid_20261121\run_train.py", "$seed", "docs\grid_20261121\runs\U_s$seed") `
                -RedirectStandardOutput (Join-Path $Doc "logs\U_s$seed.out.log") `
                -RedirectStandardError (Join-Path $Doc "logs\U_s$seed.err.log")
        }
        foreach ($j in $jobs) { $j.WaitForExit(); if ($j.ExitCode -ne 0) { throw "training job failed: $($j.Id)" } }
    }
}

if (-not $SkipEval) {
    & $Python "$Doc\grid_eval.py" prepare
    if ($LASTEXITCODE -ne 0) { throw "eval prepare failed" }
    & $Python "$Doc\grid_eval.py" run --workers $EvalWorkers --device $Device
    if ($LASTEXITCODE -ne 0) { throw "eval run failed" }
}

& $Python "$Doc\analyze_grid.py"
if ($LASTEXITCODE -ne 0) { throw "analysis failed" }
Write-Host "GRID_ROUND_DONE"
