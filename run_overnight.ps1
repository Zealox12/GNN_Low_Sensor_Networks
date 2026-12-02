Set-Location "F:\Habib\Semester 7\Deep Learning\GNN_Low_Sensor_Networks"
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"

$stamp  = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = "results_data_e\run_logs\overnight_$stamp"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Start-Transcript -Path "$logDir\master_transcript.txt" | Out-Null   # everything printed, start to finish

# keep the PC awake while this script runs
Add-Type -Namespace Win -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null

$histCsv = "results_data_e\beijing_epoch_history.csv"
$timeCsv = "results_data_e\beijing_run_times.csv"
$script:failed  = @()
$script:summary = @()
$masterStart = Get-Date

function Move-ToFailed($path) {
  $rel  = $path.Substring((Resolve-Path "results_data_e").Path.Length + 1)
  $dest = "results_data_e\_failed\overnight_$stamp\$rel"
  New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
  Move-Item $path $dest
  Write-Host "   moved partial run to $dest"
}

function Run-Beijing($d, $g, $s) {
  $name = "${d}_${g}_seed${s}"
  $dir  = "results_data_e\$d\$g\bundled\seed_$s"
  if (Test-Path "$dir\metrics.json") { Write-Host "SKIP (already done): $name"; return }
  if (Test-Path $dir) { Write-Host "partial leftover for $name"; Move-ToFailed (Resolve-Path $dir).Path }

  Write-Host "`n===== RUN: $name  $(Get-Date)"
  $log   = "$logDir\$name.log"
  $start = Get-Date
  & $py scripts\data_e\run_e.py --dataset $d --graph-mode $g --meteo-mode bundled --batch-size 64 --seed $s --device cuda 2>&1 |
      ForEach-Object { "$_" } | Tee-Object -FilePath $log | Out-Host
  $code = $LASTEXITCODE
  $end  = Get-Date; $dur = $end - $start

  $rows = @()
  foreach ($line in (Get-Content $log)) {
    if ($line -match 'epoch=(\d+)\s+train_(\w+)=([0-9eE+.\-]+)\s+val_\w+=([0-9eE+.\-]+)\s+lr=([0-9eE+.\-]+)') {
      $rows += [pscustomobject]@{ dataset=$d; graph_mode=$g; seed=$s; epoch=[int]$Matches[1]; loss_name=$Matches[2];
        train_loss=[double]$Matches[3]; val_loss=[double]$Matches[4]; lr=[double]$Matches[5] }
    }
  }
  if ($rows.Count -gt 0) {
    $rows | Export-Csv $histCsv -Append -NoTypeInformation -Encoding UTF8
    if (Test-Path $dir) { $rows | Export-Csv "$dir\history_overnight.csv" -NoTypeInformation -Encoding UTF8 }
  }
  $es = ""
  $hit = Select-String -Path $log -Pattern "early_stop" | Select-Object -First 1
  if ($hit) { $es = $hit.Line.Trim() }

  $vc = ""
  if (Test-Path "$dir\metrics.json") {
    try { $vc = (Get-Content "$dir\metrics.json" -Raw | ConvertFrom-Json).valid_cells } catch {}
    if ($vc -and $vc -ne 158366) { Write-Host "WARNING: valid_cells=$vc (expected 158366)" }
  }

  $status = "ok"; if ($code -ne 0) { $status = "FAILED" }
  $info = [pscustomobject]@{ dataset=$d; graph_mode=$g; seed=$s; status=$status; exit_code=$code; valid_cells=$vc
    start=$start.ToString("s"); end=$end.ToString("s"); minutes=[math]::Round($dur.TotalMinutes,2)
    epochs_run=$rows.Count; early_stop=$es; log=$log }
  $info | Export-Csv $timeCsv -Append -NoTypeInformation -Encoding UTF8
  if (Test-Path $dir) { $info | ConvertTo-Json | Set-Content "$dir\run_time_overnight.json" }
  $script:summary += $info

  if ($code -ne 0) {
    $script:failed += $name
    Write-Host "FAILED: $name  (exit code $code)"
    if ((Test-Path $dir) -and -not (Test-Path "$dir\metrics.json")) { Move-ToFailed (Resolve-Path $dir).Path }
  } else {
    Write-Host "OK: $name  ($([math]::Round($dur.TotalMinutes,1)) min, $($rows.Count) epochs)"
  }
}

# ======================= ENVIRONMENT =======================
Write-Host "===== ENVIRONMENT  $(Get-Date)"
& $py -c "import torch,numpy,pandas;print('torch',torch.__version__,'| cuda',torch.cuda.is_available(),'| numpy',numpy.__version__,'| pandas',pandas.__version__)" 2>&1 | ForEach-Object { "$_" }
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv 2>&1 | ForEach-Object { "$_" }
}

# ======================= PHASE A: BEIJING =======================
Write-Host "`n############ PHASE A: BEIJING  $(Get-Date) ############"
$beijingOk = $true
if (-not (Test-Path scripts\data_e\run_e.py)) { Write-Host "scripts\data_e\run_e.py not found: skipping Beijing"; $beijingOk = $false }
$datasets = @("beijing_N05","beijing_N10","beijing_N17","beijing_N34","beijing_N05_burst","beijing_N34_burst")
foreach ($d in $datasets) { if (-not (Test-Path "data_e\built\$d\metadata.json")) { Write-Host "MISSING built data: $d"; $beijingOk = $false } }

if ($beijingOk) {
  Write-Host "`n===== BEIJING SMOKE GATE (N05_burst, dynamic)"
  $old = "results_data_e\_smoke\beijing_N05_burst\dynamic"
  if (Test-Path $old) { Remove-Item $old -Recurse -Force }
  & $py scripts\data_e\run_e.py --dataset beijing_N05_burst --graph-mode dynamic --meteo-mode bundled --batch-size 64 --seed 42 --device cuda --smoke 2>&1 |
      ForEach-Object { "$_" } | Tee-Object -FilePath "$logDir\beijing_smoke_gate.log" | Out-Host
  if ($LASTEXITCODE -ne 0) {
    Write-Host "`nBEIJING SMOKE GATE FAILED: skipping all Beijing runs (see $logDir\beijing_smoke_gate.log). Moving on to RQ2."
    $beijingOk = $false
  } else { Write-Host "BEIJING SMOKE GATE OK" }
}

if ($beijingOk) {
  foreach ($d in $datasets) {
    foreach ($g in @("none","static","dynamic")) {
      foreach ($s in @(42,43,44)) { Run-Beijing $d $g $s }
    }
  }
  Write-Host "`n===== BEIJING SUMMARY"
  $script:summary | Format-Table dataset, graph_mode, seed, status, valid_cells, minutes, epochs_run -AutoSize |
    Out-String | Tee-Object -FilePath "$logDir\beijing_summary.txt" | Out-Host
  $script:summary | Export-Csv "$logDir\beijing_summary.csv" -NoTypeInformation -Encoding UTF8
  if (Test-Path scripts\data_e\summarize_e.py) { Write-Host "`n--- summarize_e.py"; & $py scripts\data_e\summarize_e.py 2>&1 | ForEach-Object { "$_" } | Out-Host }
}
Write-Host "`n############ PHASE A DONE  $(Get-Date) | failed Beijing runs: $($script:failed.Count) ############"
$script:failed

# ======================= PHASE B: RQ2 (Karachi D and F) =======================
Write-Host "`n############ PHASE B: RQ2  $(Get-Date) ############"
if (Test-Path .\run_rq2_full.ps1) {
  & powershell -NoProfile -ExecutionPolicy Bypass -File .\run_rq2_full.ps1 2>&1 | ForEach-Object { "$_" } | Out-Host
} else {
  Write-Host "run_rq2_full.ps1 not found in the project folder: RQ2 skipped. Save it and run it by itself."
}
Write-Host "`n############ PHASE B DONE  $(Get-Date) ############"

# ======================= FINISH =======================
$total = (Get-Date) - $masterStart
Write-Host "`n===== EVERYTHING FINISHED. Total time: $([math]::Round($total.TotalHours,2)) hours"
Write-Host "Beijing logs: $logDir"
Write-Host "RQ2 logs:     results_new\run_logs\rq2_*"
[Win.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null   # allow sleep again
Stop-Transcript | Out-Null