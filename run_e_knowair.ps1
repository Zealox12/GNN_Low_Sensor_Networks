# run_e_knowair.ps1 : 9 runs on cone90 (none/static/dynamic x 3 seeds) + 3 runs on cone45 (dynamic)
$env:PYTHONUNBUFFERED = "1"; $env:PYTHONPATH = (Get-Location).Path
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results_data_e\run_logs | Out-Null
$csv = "results_data_e\run_times_e.csv"
if (-not (Test-Path $csv)) { "dataset,graph,seed,status,seconds" | Out-File $csv -Encoding utf8 }
$jobs = @()
foreach ($g in "none","static","dynamic") { foreach ($s in 42,43,44) { $jobs += ,@("knowair_cone90",$g,$s) } }
foreach ($s in 42,43,44) { $jobs += ,@("knowair_cone45","dynamic",$s) }
$i = 0
foreach ($j in $jobs) {
  $i++; $ds=$j[0]; $g=$j[1]; $s=$j[2]
  $out = "results_data_e\$ds\$g\bundled\seed_$s"
  if (Test-Path "$out\metrics.json") { Write-Host "[$i/12] SKIP finished: $ds $g seed $s"; continue }
  if (Test-Path $out) { Write-Host "removing partial folder $out"; Remove-Item -Recurse -Force $out }
  Write-Host "=== [$i/12] $ds $g seed $s  $(Get-Date -Format HH:mm:ss) ==="
  $log = "results_data_e\run_logs\${ds}_${g}_seed$s.log"
  $sw = [Diagnostics.Stopwatch]::StartNew()
  & $py scripts\data_e\run_e.py --dataset $ds --graph-mode $g --meteo-mode bundled --batch-size 16 --seed $s --device cuda 2>&1 | Tee-Object -FilePath $log
  $sw.Stop()
  $status = if (Test-Path "$out\metrics.json") { "ok" } else { "failed" }
  "$ds,$g,$s,$status,$([math]::Round($sw.Elapsed.TotalSeconds,1))" | Add-Content $csv -Encoding utf8
}
Write-Host "ALL DONE $(Get-Date -Format HH:mm:ss). Check $csv for failed rows."