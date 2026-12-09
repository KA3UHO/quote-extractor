param([switch]$Quick)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"

$py = ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Host "Нет .venv, сначала .\setup.ps1"; exit 1 }
$log = "run_all.log"
$start = Get-Date
Set-Content -Path $log -Value "" -Encoding utf8

function Step {
    param([string[]]$ArgList)
    "==> python $($ArgList -join ' ')" | Tee-Object -FilePath $log -Append
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $py @ArgList 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { Write-Host "Шаг упал с кодом $code, лог в $log"; exit $code }
}

if ($Quick) { $exp = @("--axes", "A,B,F") } else { $exp = @("--all") }

Step @("doctor.py")
Step @("-m", "pytest", "-q")
Step @("eval/gold/make_docs.py", "--check")
Step @("eval/run_eval.py", "--stage", "retrieval")
Step @("eval/run_eval.py", "--baseline")
Step (@("experiments/run_experiments.py") + $exp)
Step @("docs/build_approaches.py")
Step @("docs/check_approaches.py")

"==> Созданные или обновлённые файлы:" | Tee-Object -FilePath $log -Append
Get-ChildItem -Path eval\results, experiments\results, docs, eval\gold -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.LastWriteTime -ge $start -and $_.FullName -notmatch "__pycache__" } |
    ForEach-Object { Resolve-Path -Relative $_.FullName } | Sort-Object | Tee-Object -FilePath $log -Append
$log
