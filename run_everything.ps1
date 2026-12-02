# run_everything.ps1
$ErrorActionPreference = "Continue"
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results_new\run_logs | Out-Null
$timesCsv = "results_new\run_times_all.csv"
if (-not (Test-Path $timesCsv)) { "variant,graph,meteo,seed,status,seconds" | Out-File $timesCsv -Encoding utf8 }

# 1. Overwrite: delete old results for these 6 configs
foreach ($t in "D\dynamic_srcmask","D\none","D\static_srcmask","F\dynamic_srcmask_splitclk","F\none_splitclk","F\static_srcmask_splitclk") {
  $p = "results_new\phase3\$t"
  if (Test-Path $p) { Remove-Item -Recurse -Force $p }
}

# 2. 36 neural runs
$configs = @(
  @{v="D"; g="dynamic"; f=@("--mask-offline-sources")},
  @{v="D"; g="none";    f=@()},
  @{v="D"; g="static";  f=@("--mask-offline-sources")},
  @{v="F"; g="dynamic"; f=@("--mask-offline-sources","--split-clocks")},
  @{v="F"; g="none";    f=@("--split-clocks")},
  @{v="F"; g="static";  f=@("--mask-offline-sources","--split-clocks")}
)
foreach ($c in $configs) { foreach ($m in "weather_lstm","era5_oracle") { foreach ($s in 42,43,44) {
  $log = "results_new\run_logs\$($c.v)_$($c.g)_${m}_seed$s.log"
  Write-Host "=== $($c.v) $($c.g) $m seed $s ==="
  $sw = [Diagnostics.Stopwatch]::StartNew()
  & $py scripts\run_phase2.py --mode main --variant $c.v --graph-mode $c.g --meteo-mode $m --device cuda --seed $s @($c.f) 2>&1 |
    ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding UTF8 }
  $sw.Stop()
  $status = if ($LASTEXITCODE -eq 0) { "ok" } else { "failed" }
  "$($c.v),$($c.g),$m,$s,$status,$([math]::Round($sw.Elapsed.TotalSeconds,1))" | Add-Content $timesCsv -Encoding utf8
}}}

# 3. Classical baselines
if (Test-Path scripts\run_classical_baselines.py) {
  & $py scripts\run_classical_baselines.py --variant both
} else { Write-Host "SKIPPED: scripts\run_classical_baselines.py not found (paste agent prompt 1)" }

# 4. Consolidation
if (Test-Path scripts\consolidate_results.py) {
  & $py scripts\consolidate_results.py
} else { Write-Host "SKIPPED: scripts\consolidate_results.py not found (paste agent prompt 2)" }

Write-Host "DONE. Check results_new\run_times_all.csv for failed runs."