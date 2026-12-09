param([switch]$WithVlm)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Checked {
    param([string]$Exe, [string[]]$ArgList)
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) { throw "Команда упала: $Exe $($ArgList -join ' ')" }
}

$py = $null
foreach ($cand in @(@("py", "-3.11"), @("py", "-3"), @("python"))) {
    $exe = $cand[0]
    $rest = @($cand | Select-Object -Skip 1)
    if (Get-Command $exe -ErrorAction SilentlyContinue) {
        & $exe @rest -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) { $py = $cand; break }
    }
}
if (-not $py) {
    Write-Host "Нужен Python 3.11+: winget install Python.Python.3.11"
    exit 1
}

$venvPy = ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    $rest = @($py | Select-Object -Skip 1)
    Invoke-Checked $py[0] ($rest + @("-m", "venv", ".venv"))
}
Invoke-Checked $venvPy @("-m", "pip", "install", "--upgrade", "pip")
Invoke-Checked $venvPy @("-m", "pip", "install", "-e", ".[dev,dense,plots]")

if (-not (Get-Command tesseract -ErrorAction SilentlyContinue)) {
    Write-Host "tesseract не найден. Установите одним из способов и добавьте в PATH (обычно C:\Program Files\Tesseract-OCR):"
    Write-Host "  winget install UB-Mannheim.TesseractOCR   (в установщике отметить Russian)"
    Write-Host "  choco install tesseract"
} elseif (-not ((tesseract --list-langs 2>&1) -match "^rus$")) {
    Write-Host "У tesseract нет русского языка: переустановите с Russian или положите rus.traineddata в tessdata"
}

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "ollama не найден. Скачайте и установите: https://ollama.com/download"
    Write-Host "Потом запустите Ollama и снова .\setup.ps1"
    exit 1
}
ollama list *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "ollama установлен, но не запущен. Запустите приложение Ollama или 'ollama serve'"
    exit 1
}

foreach ($m in @("qwen3:1.7b", "qwen3:0.6b", "qwen3:4b")) { Invoke-Checked "ollama" @("pull", $m) }
if ($WithVlm) { Invoke-Checked "ollama" @("pull", "qwen2.5vl:3b") }

Invoke-Checked $venvPy @("-c", "from sentence_transformers import SentenceTransformer as S; [S(m) for m in ('BAAI/bge-m3', 'intfloat/multilingual-e5-small')]")

& $venvPy doctor.py
exit $LASTEXITCODE
