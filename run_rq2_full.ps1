Set-Location "F:\Habib\Semester 7\Deep Learning\GNN_Low_Sensor_Networks"
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"

$IncludeCosine = $false   # set $true only after the cosine-cone prompt has been applied
$RunSmokeGate  = $true    # 1-epoch check before the long batch; stops the script if it fails

$stamp  = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = "results_new\run_logs\rq2_$stamp"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Start-Transcript -Path "$logDir\session_transcript.txt" | Out-Null
$histCsv = "results_new\rq2_epoch_history.csv"
$timeCsv = "results_new\rq2_run_times.csv"
$resultsRoot = (Resolve-Path "results_new").Path
$script:failed = @()
$script:summary = @()

function Move-ToFailed($dir) {
  $rel = $dir.FullName.Substring($resultsRoot.Length + 1)
  $dest = "results_failed\rq2_$stamp\$rel"
  New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
  Move-Item $dir.FullName $dest
  Write-Host "   moved partial run to $dest"
}

function Test-RunMatch($d, $g, $cone, $s, $isF) {
  $seg = $d.FullName.Split('\'); $n = $seg.Count
  if ($seg[$n-1] -ne "seed_$s") { return $false }
  if ($seg[$n-2] -ne "weather_lstm") { return $false }
  $tokens = $seg[$n-3].Split('_')
  $req = @($g, "srcmask", "resid")
  if ($isF) { $req += "splitclk" }
  if ($cone -eq "90")     { $req += "cone90" }
  if ($cone -eq "135")    { $req += "cone135" }
  if ($cone -eq "cosine") { $req += "conecos" }
  if ($tokens.Count -ne $req.Count) { return $false }
  foreach ($t in $req) { if ($tokens -notcontains $t) { return $false } }
  return $true
}

function Get-MatchingDirs($v, $g, $cone, $s) {
  $isF = ($v -eq "F")
  Get-ChildItem "results_new\phase3\$v" -Directory -Recurse -Filter "seed_$s" -ErrorAction SilentlyContinue |
    Where-Object { Test-RunMatch $_ $g $cone $s $isF }
}

function Test-HasMetrics($dir) {
  return [bool](Get-ChildItem $dir.FullName -Recurse -Filter metrics.json -ErrorAction SilentlyContinue)
}

function Run-One($v, $g, $cone, $s) {
  $name = "${v}_${g}_cone${cone}_resid_seed${s}"
  $existing = @(Get-MatchingDirs $v $g $cone $s)
  foreach ($d in $existing) {
    if (Test-HasMetrics $d) { Write-Host "SKIP (already done): $name"; return }
    Write-Host "partial leftover found for $name"; Move-ToFailed $d
  }

  $a = @("--mode","main","--variant",$v,"--graph-mode",$g,"--meteo-mode","weather_lstm",
         "--mask-offline-sources","--residual-head","--device","cuda","--seed","$s")
  if ($v -eq "F") { $a += "--split-clocks" }
  if ($cone -ne "45") { $a += @("--wind-cone", $cone) }

  Write-Host "`n===== RUN: $name  $(Get-Date)"
  Write-Host "      scripts\run_phase2.py $($a -join ' ')"
  $log = "$logDir\$name.log"
  $start = Get-Date
  & $py scripts\run_phase2.py @a 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log | Out-Host
  $code = $LASTEXITCODE
  $end = Get-Date; $dur = $end - $start

  $rows = @()
  foreach ($line in (Get-Content $log)) {
    if ($line -match 'epoch=(\d+)\s+train_(\w+)=([0-9eE+.\-]+)\s+val_\w+=([0-9eE+.\-]+)\s+lr=([0-9eE+.\-]+)') {
      $rows += [pscustomobject]@{ variant=$v; graph_mode=$g; wind_cone=$cone; seed=$s; epoch=[int]$Matches[1];
        loss_name=$Matches[2]; train_loss=[double]$Matches[3]; val_loss=[double]$Matches[4]; lr=[double]$Matches[5] }
    }
  }
  $es = ""
  $hit = Select-String -Path $log -Pattern "early_stop" | Select-Object -First 1
  if ($hit) { $es = $hit.Line.Trim() }

  $runDir = ""
  if ($code -eq 0) {
    $mf = Get-ChildItem "results_new\phase3\$v" -Recurse -Filter metrics.json -ErrorAction SilentlyContinue |
          Where-Object { $_.LastWriteTime -ge $start.AddSeconds(-5) } | Select-Object -First 1
    if ($mf) { $runDir = $mf.DirectoryName }
  }
  if ($rows.Count -gt 0) {
    $rows | Export-Csv $histCsv -Append -NoTypeInformation -Encoding UTF8
    if ($runDir) { $rows | Export-Csv "$runDir\history_rq2.csv" -NoTypeInformation -Encoding UTF8 }
  }

  $status = "ok"; if ($code -ne 0) { $status = "FAILED" }
  $info = [pscustomobject]@{ variant=$v; graph_mode=$g; wind_cone=$cone; seed=$s; status=$status; exit_code=$code
    start=$start.ToString("s"); end=$end.ToString("s"); minutes=[math]::Round($dur.TotalMinutes,2)
    epochs_run=$rows.Count; early_stop=$es; run_dir=$runDir; log=$log }
  $info | Export-Csv $timeCsv -Append -NoTypeInformation -Encoding UTF8
  if ($runDir) { $info | ConvertTo-Json | Set-Content "$runDir\run_time_rq2.json" }
  $script:summary += $info

  if ($code -ne 0) {
    $script:failed += $name
    Write-Host "FAILED: $name  (exit code $code)"
    Get-ChildItem "results_new\phase3\$v" -Directory -Recurse -Filter "seed_$s" -ErrorAction SilentlyContinue |
      Where-Object { $_.CreationTime -ge $start.AddSeconds(-5) -and -not (Test-HasMetrics $_) } |
      ForEach-Object { Move-ToFailed $_ }
  } else {
    Write-Host "OK: $name  ($([math]::Round($dur.TotalMinutes,1)) min, $($rows.Count) epochs)"
  }
}

# ---- 0. ENVIRONMENT -------------------------------------------------------------------
Write-Host "===== ENVIRONMENT  $(Get-Date)"
& $py -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())" 2>&1 | ForEach-Object { "$_" }
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv 2>&1 | ForEach-Object { "$_" }
}
& $py scripts\run_phase2.py --help 2>&1 | ForEach-Object { "$_" } | Set-Content "$logDir\run_phase2_help.txt"
Write-Host "wind-cone options in this version:"
Select-String -Path "$logDir\run_phase2_help.txt" -Pattern "wind-cone" | ForEach-Object { "   " + $_.Line.Trim() }

# ---- 1. SMOKE GATE --------------------------------------------------------------------
if ($RunSmokeGate) {
  Get-ChildItem results_new -Directory -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -like "*rq2gate*" } | ForEach-Object { Remove-Item $_.FullName -Recurse -Force }
  Write-Host "`n===== SMOKE GATE (D, dynamic, residual head, 1 epoch)"
  & $py scripts\run_phase2.py --mode smoke --variant D --graph-mode dynamic --meteo-mode weather_lstm `
        --mask-offline-sources --residual-head --epochs 1 --device cuda --seed 42 --smoke-tag rq2gate 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath "$logDir\smoke_gate.log" | Out-Host
  if ($LASTEXITCODE -ne 0) {
    Write-Host "`nSMOKE GATE FAILED: stopping before the long batch. Paste the last 25 lines above."
    Stop-Transcript | Out-Null; return
  }
  Write-Host "SMOKE GATE OK"
}

# ---- 2. PART 1: residual head x {none, static, dynamic 45} on D and F, seeds 42-44 ----
foreach ($v in @("D","F")) {
  foreach ($g in @("none","static","dynamic")) {
    foreach ($s in @(42,43,44)) { Run-One $v $g "45" $s }
  }
}

# ---- 3. PART 2: dynamic graph with wider cones, residual head --------------------------
$cones = @("90","135")
if ($IncludeCosine) { $cones += "cosine" }
foreach ($v in @("D","F")) {
  foreach ($c in $cones) {
    foreach ($s in @(42,43,44)) { Run-One $v "dynamic" $c $s }
  }
}

# ---- 4. SUMMARY AND POST-PROCESSING ----------------------------------------------------
Write-Host "`n===== SUMMARY"
$script:summary | Format-Table variant, graph_mode, wind_cone, seed, status, minutes, epochs_run -AutoSize |
  Out-String | Tee-Object -FilePath "$logDir\summary.txt" | Out-Host
$script:summary | Export-Csv "$logDir\summary.csv" -NoTypeInformation -Encoding UTF8
if (Test-Path scripts\consolidate_results.py) { Write-Host "`n--- consolidate_results.py"; & $py scripts\consolidate_results.py 2>&1 | ForEach-Object { "$_" } | Out-Host }
if (Test-Path scripts\make_rq2_figure.py)     { Write-Host "`n--- make_rq2_figure.py";     & $py scripts\make_rq2_figure.py 2>&1 | ForEach-Object { "$_" } | Out-Host }
Write-Host "`n===== ALL DONE. Failed runs: $($script:failed.Count)"
$script:failed
Write-Host "All logs saved in: $logDir"
Stop-Transcript | Out-Null