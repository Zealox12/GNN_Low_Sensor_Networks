# run_rq2.ps1 : set $RunDCones = $false if you want to skip the D wide-cone runs
$RunDCones = $true
$env:PYTHONUNBUFFERED = "1"; $env:PYTHONPATH = (Get-Location).Path
$py = ".\.venv\Scripts\python.exe"
$logd = "results_new\run_logs_rq2"; New-Item -ItemType Directory -Force $logd | Out-Null
$csv = "results_new\run_times_rq2.csv"
if (-not (Test-Path $csv)) { "variant,graph,cone,seed,status,seconds" | Out-File $csv -Encoding utf8 }

function Get-SeedDir($v,$g,$cone,$s) {
  $base = "results_new\phase3\$v"
  if (-not (Test-Path $base)) { return $null }
  Get-ChildItem $base -Directory | Where-Object {
    $_.Name -like "$g*" -and $_.Name -like "*resid*" -and
    (($cone -eq "45" -and $_.Name -notlike "*cone*") -or ($cone -ne "45" -and $_.Name -like "*cone$cone*"))
  } | ForEach-Object { "$($_.FullName)\weather_lstm\seed_$s" } | Where-Object { Test-Path $_ } | Select-Object -First 1
}

$jobs = @()
foreach ($v in "D","F") { foreach ($g in "none","static","dynamic") { foreach ($s in 42,43,44) { $jobs += ,@($v,$g,"45",$s) } } }
foreach ($v in "D","F") {
  if ($v -eq "D" -and -not $RunDCones) { continue }
  foreach ($c in "90","135") { foreach ($s in 42,43,44) { $jobs += ,@($v,"dynamic",$c,$s) } }
}
$n = $jobs.Count; $i = 0
foreach ($j in $jobs) {
  $i++; $v=$j[0]; $g=$j[1]; $c=$j[2]; $s=$j[3]
  $d = Get-SeedDir $v $g $c $s
  if ($d -and (Test-Path "$d\metrics.json")) { Write-Host "[$i/$n] SKIP finished $v $g cone$c seed $s"; continue }
  if ($d) { Write-Host "removing partial $d"; Remove-Item -Recurse -Force $d }
  $flags = @()
  if ($v -eq "D" -and $g -ne "none") { $flags += "--mask-offline-sources" }
  if ($v -eq "F") { if ($g -ne "none") { $flags += "--mask-offline-sources" }; $flags += "--split-clocks" }
  if ($c -ne "45") { $flags += @("--wind-cone",$c) }
  Write-Host "=== [$i/$n] $v $g cone$c seed $s  $(Get-Date -Format HH:mm:ss) ==="
  $sw = [Diagnostics.Stopwatch]::StartNew()
  & $py scripts\run_phase2.py --mode main --variant $v --graph-mode $g --meteo-mode weather_lstm --residual-head --device cuda --seed $s @flags 2>&1 | Tee-Object -FilePath "$logd\${v}_${g}_cone${c}_seed$s.log"
  $sw.Stop()
  $d2 = Get-SeedDir $v $g $c $s
  $ok = $d2 -and (Test-Path "$d2\metrics.json")
  "$v,$g,$c,$s,$(if ($ok) {'ok'} else {'failed'}),$([math]::Round($sw.Elapsed.TotalSeconds,1))" | Add-Content $csv -Encoding utf8
  if ($i -eq 1 -and -not $ok) { Write-Host "FIRST RUN FAILED - stopping. Check $logd"; exit 1 }
}
Write-Host "RQ2 DONE $(Get-Date -Format HH:mm:ss). Check $csv for failed rows."
