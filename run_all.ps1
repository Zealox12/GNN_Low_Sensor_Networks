Set-Location "F:\Habib\Semester 7\Deep Learning\GNN_Low_Sensor_Networks"
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"

# $true  = finished runs that have no epoch history yet (e.g. old A/B/C seed 42) are MOVED to
#          results_replaced\<stamp>\ and rerun, so every run gets full records.
# $false = finished runs are skipped (they will have no epoch history).
$ForceRerun = $true

$stamp  = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = "results_new\run_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$histCsv = "results_new\all_epoch_history.csv"
$timeCsv = "results_new\all_run_times.csv"
$script:failed = @()

function Test-Done($dir) {
  return ((Test-Path $dir) -and [bool](Get-ChildItem $dir -Recurse -Filter metrics.json -ErrorAction SilentlyContinue))
}
function Test-Recorded($dir) {
  return ((Test-Path $dir) -and [bool](Get-ChildItem $dir -Recurse -Filter history.csv -ErrorAction SilentlyContinue))
}

function Run-One($variant, $meteo, $seed, $extra, $dir, $tag) {
  $name = "${variant}_${tag}_${meteo}_seed${seed}"

  if (Test-Recorded $dir) { Write-Host "SKIP (done and recorded): $name"; return }
  if (Test-Done $dir) {
    if (-not $ForceRerun) { Write-Host "SKIP (done, no epoch history): $name"; return }
    $dest = "results_replaced\$stamp\" + $dir.Substring("results_new\".Length)
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    Move-Item $dir $dest
    Write-Host "moved previous finished run to $dest"
  }
  elseif (Test-Path $dir) { Remove-Item $dir -Recurse -Force }   # leftover from a crashed run

  Write-Host "`n=== RUN: $name  $(Get-Date) ==="
  $log   = "$logDir\$name.log"
  $start = Get-Date
  & $py scripts\run_phase2.py --mode main --variant $variant --meteo-mode $meteo --device cuda --seed $seed @extra 2>&1 | Tee-Object -FilePath $log
  $code = $LASTEXITCODE
  $end  = Get-Date
  $dur  = $end - $start

  # parse epoch lines: epoch=001 train_huber=... val_huber=... lr=...
  $rows = @()
  foreach ($line in (Get-Content $log)) {
    if ($line -match 'epoch=(\d+)\s+train_(\w+)=([0-9eE+.\-]+)\s+val_\w+=([0-9eE+.\-]+)\s+lr=([0-9eE+.\-]+)(.*)$') {
      $m = $Matches
      $gpu = ""
      if ($m[6] -match 'gpu_max_memory_allocated_gb=([0-9.]+)') { $gpu = $Matches[1] }
      $rows += [pscustomobject]@{
        variant = $variant; meteo_mode = $meteo; run_tag = $tag; seed = $seed
        epoch = [int]$m[1]; loss_name = $m[2]
        train_loss = [double]$m[3]; val_loss = [double]$m[4]; lr = [double]$m[5]
        gpu_max_gb = $gpu
      }
    }
  }
  $es = ""
  $hit = Select-String -Path $log -Pattern "early_stop" | Select-Object -First 1
  if ($hit) { $es = $hit.Line.Trim() }

  # locate this run's folder from the metrics.json written during the run
  $runDir = ""
  if ($code -eq 0) {
    $mf = Get-ChildItem results_new -Recurse -Filter metrics.json -ErrorAction SilentlyContinue |
          Where-Object { $_.LastWriteTime -ge $start.AddSeconds(-5) } | Select-Object -First 1
    if ($mf) { $runDir = $mf.DirectoryName }
  }

  if ($rows.Count -gt 0) {
    $rows | Export-Csv $histCsv -Append -NoTypeInformation -Encoding UTF8
    if ($runDir) { $rows | Export-Csv "$runDir\history.csv" -NoTypeInformation -Encoding UTF8 }
  }

  $status = "ok"
  if ($code -ne 0) { $status = "FAILED" }
  $info = [pscustomobject]@{
    variant = $variant; meteo_mode = $meteo; run_tag = $tag; seed = $seed; status = $status
    start = $start.ToString("s"); end = $end.ToString("s")
    seconds = [int]$dur.TotalSeconds; minutes = [math]::Round($dur.TotalMinutes, 1)
    epochs_run = $rows.Count; early_stop = $es; run_dir = $runDir; log = $log
  }
  $info | Export-Csv $timeCsv -Append -NoTypeInformation -Encoding UTF8
  if ($runDir) { $info | ConvertTo-Json | Set-Content "$runDir\run_time.json" }

  if ($code -ne 0) {
    $script:failed += $name
    Write-Host "FAILED: $name"
    if ((Test-Path $dir) -and -not (Test-Done $dir)) { Remove-Item $dir -Recurse -Force }
  } else {
    Write-Host "OK: $name  ($([math]::Round($dur.TotalMinutes,1)) min, $($rows.Count) epochs)"
  }
}

$dArgs   = @("--graph-mode","dynamic","--mask-offline-sources")
$fArgs   = @("--graph-mode","dynamic","--mask-offline-sources","--split-clocks")
$abcArgs = @("--graph-mode","dynamic")

# D and F, both weather modes, seeds 42-44
foreach ($meteo in @("weather_lstm","era5_oracle")) {
  foreach ($s in @(42,43,44)) {
    Run-One "D" $meteo $s $dArgs "results_new\phase3\D\dynamic_srcmask\$meteo\seed_$s" "dynamic_srcmask"
    Run-One "F" $meteo $s $fArgs "results_new\phase3\F\dynamic_srcmask_splitclk\$meteo\seed_$s" "dynamic_srcmask_splitclk"
  }
}

# A, B, C, both weather modes, seeds 42-44
foreach ($meteo in @("weather_lstm","era5_oracle")) {
  $root = "phase2"
  if ($meteo -eq "weather_lstm") { $root = "phase2_weather" }
  foreach ($v in @("A","B","C")) {
    foreach ($s in @(42,43,44)) {
      Run-One $v $meteo $s $abcArgs "results_new\$root\$v\seed_$s" "dynamic"
    }
  }
}

# mean and SD over seeds for every configuration
if (Test-Path scripts\aggregate_all_seeds.py) { & $py scripts\aggregate_all_seeds.py }
else { Write-Host "scripts\aggregate_all_seeds.py not found: save it, then run it once" }

Write-Host "`n=== ALL DONE. Failed runs: $($script:failed.Count) ==="
$script:failed