<#
.SYNOPSIS
  One-command Windows installer for PolyStrata + Qwen4-35B-A3B Guillotine 160E v2.
  Repo: https://github.com/disneyyensid6-cmyk/gguf-guillotine
  Model: https://huggingface.co/shpongleholic/Qwen4-35B-A3B-Guillotine-160E-GGUF

.USAGE
  Interactive (recommended):
    irm https://raw.githubusercontent.com/disneyyensid6-cmyk/gguf-guillotine/main/install-polystrata-160e.ps1 | iex

  Optional environment overrides before piping to iex:
    $env:INSTALL_DIR     = "D:\Qwen4-160E"   # target folder (avoid C:\ if low on space)
    $env:PORT            = "8084"            # local Web UI & OpenAI API port
    $env:ENGRAM_PATH     = "D:\...\00002-of-00002.gguf"  # reuse existing 11.52 GB Engram shard
    $env:LOCAL_MODEL_DIR = "D:\...\folder"   # reuse already-downloaded 160E v2 folder
    $env:NON_INTERACTIVE = "1"               # skip prompts
    $env:SKIP_LAUNCH     = "1"               # do not launch server after install
#>

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
try {
    [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    $OutputEncoding = [Console]::OutputEncoding
} catch {}

function Write-Utf8NoBom([string]$Path, [string]$Text) {
    [System.IO.File]::WriteAllText($Path, $Text, (New-Object System.Text.UTF8Encoding($false)))
}

function Write-Banner {
    Write-Host ""
    Write-Host "=================================================================" -ForegroundColor Cyan
    Write-Host "  PolyStrata + Qwen4-35B-A3B Guillotine 160E v2  (Windows CUDA)" -ForegroundColor Green
    Write-Host "  ВНИМАНИЕ. 160E v2 экспериментальная. Возможны бессвязные ответы и ошибки в простых условиях." -ForegroundColor Yellow
    Write-Host "  Для повседневной работы рекомендуем исходную Qwen4 256E. Веса v2 не менялись." -ForegroundColor Yellow
    Write-Host "  Experimental model. V2 can produce incoherent or incorrect replies." -ForegroundColor Yellow
    Write-Host "  GitHub : https://github.com/disneyyensid6-cmyk/gguf-guillotine" -ForegroundColor Gray
    Write-Host "  Model  : shpongleholic/Qwen4-35B-A3B-Guillotine-160E-GGUF (v2)" -ForegroundColor Gray
    Write-Host "=================================================================" -ForegroundColor Cyan
    Write-Host ""
}

function Write-Step([string]$Num, [string]$Text) {
    Write-Host ""
    Write-Host "[$Num] $Text" -ForegroundColor Cyan
}

function Write-Ok([string]$Text)   { Write-Host "  [OK] $Text" -ForegroundColor Green }
function Write-Warn([string]$Text) { Write-Host "  [!]  $Text" -ForegroundColor Yellow }
function Write-Err([string]$Text)  { Write-Host "  [X]  $Text" -ForegroundColor Red }

function Find-Python64 {
    $candidates = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        try {
            $exe = & py -3 -c "import sys; print(sys.executable if sys.version_info >= (3,10) and sys.maxsize > 2**32 else '')" 2>$null
            if ($exe -and (Test-Path $exe.Trim())) { return $exe.Trim() }
        } catch {}
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        try {
            $exe = & python -c "import sys; print(sys.executable if sys.version_info >= (3,10) and sys.maxsize > 2**32 else '')" 2>$null
            if ($exe -and (Test-Path $exe.Trim()) -and ($exe -notmatch 'WindowsApps')) { return $exe.Trim() }
        } catch {}
    }
    foreach ($v in @('313', '312', '311', '310')) {
        $p = Join-Path $env:LOCALAPPDATA "Programs\Python\Python$v\python.exe"
        if (Test-Path $p) { return $p }
    }
    return $null
}

function Ensure-Python64 {
    $py = Find-Python64
    if ($py) { return $py }
    Write-Warn "Python 3.10+ (64-bit) не найден. Устанавливаю Python 3.12 для текущего пользователя (без прав админа)..."
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        & winget install -e --id Python.Python.3.12 --scope user --silent --source winget --accept-package-agreements --accept-source-agreements --disable-interactivity | Out-Null
        $py = Find-Python64
        if ($py) { return $py }
    }
    $pySetup = Join-Path $env:TEMP "python-3.12.10-amd64.exe"
    Write-Host "  Скачиваю установщик с python.org..."
    & curl.exe -fL --retry 3 "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe" -o $pySetup
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $pySetup)) {
        throw "Не удалось скачать Python 3.12. Установите 64-bit Python 3.12 с https://www.python.org/downloads/ и повторите."
    }
    Start-Process -FilePath $pySetup -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_launcher=1 Include_test=0" -Wait
    $py = Find-Python64
    if (-not $py) {
        throw "Python установился, но не найден в PATH. Переоткройте PowerShell и запустите команду ещё раз."
    }
    return $py
}

function Format-Bytes([long]$Bytes) {
    if ($Bytes -ge 1GB) { return "$([math]::Round($Bytes / 1GB, 2)) ГБ" }
    if ($Bytes -ge 1MB) { return "$([math]::Round($Bytes / 1MB, 1)) МБ" }
    return "$([math]::Round($Bytes / 1KB, 1)) КБ"
}

function Download-WithResume([string]$Url, [string]$DestPath, [long]$ExpectedSize, [string]$Label) {
    if ((Test-Path $DestPath) -and ((Get-Item $DestPath).Length -eq $ExpectedSize)) {
        Write-Ok "$Label уже скачан ($(Format-Bytes $ExpectedSize))"
        return
    }
    $partPath = "$DestPath.part"
    if ((Test-Path $DestPath) -and ((Get-Item $DestPath).Length -ne $ExpectedSize)) {
        Write-Warn "$Label имеет неполный размер, докачиваю..."
        Move-Item -Path $DestPath -Destination $partPath -Force
    }
    Write-Host "  Скачиваю $Label ($([math]::Round($ExpectedSize / 1MB, 1)) МБ, поддерживается докачка)..." -ForegroundColor White
    $curl = (Get-Command curl.exe -ErrorAction SilentlyContinue)
    if ($curl) {
        & curl.exe -fL -C - --retry 5 --retry-delay 3 --progress-bar $Url -o $partPath
        if ($LASTEXITCODE -ne 0) {
            throw "Ошибка скачивания $Label (curl exit $LASTEXITCODE). Повторите запуск — докачка продолжится с места обрыва."
        }
    } else {
        Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $partPath
    }
    $actual = (Get-Item $partPath).Length
    if ($actual -ne $ExpectedSize) {
        throw "Размер файла $Label не совпал: получено $actual байт, ожидалось $ExpectedSize байт. Перезапустите установщик для докачки."
    }
    Move-Item -Path $partPath -Destination $DestPath -Force
    Write-Ok "$Label проверен ($actual байт)"
}

function Link-Or-Copy([string]$Src, [string]$Dst) {
    if (Test-Path $Dst) { Remove-Item $Dst -Force }
    $srcDrive = [System.IO.Path]::GetPathRoot((Resolve-Path $Src).Path)
    $dstDrive = [System.IO.Path]::GetPathRoot($Dst)
    if ($srcDrive -eq $dstDrive) {
        try {
            New-Item -ItemType HardLink -Path $Dst -Target (Resolve-Path $Src).Path -ErrorAction Stop | Out-Null
            return "hardlink"
        } catch {}
    }
    Copy-Item -Path $Src -Destination $Dst -Force
    return "copy"
}

function Resolve-PolyStrataRelease {
    $fallbackTag = "v0.2.20-poly.18"
    $fallbackUrl = "https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.20-poly.18/strata-poly-windows-x64-932700327a247a50.zip"
    try {
        $headers = @{ "User-Agent" = "gguf-guillotine-installer" }
        $rel = Invoke-RestMethod -UseBasicParsing -Uri "https://api.github.com/repos/simplexai-labs/PolyStrata/releases/latest" -Headers $headers -TimeoutSec 15
        $asset = $rel.assets | Where-Object {
            $_.name -match '^strata-poly-windows-x64-[0-9a-f]+\.zip$'
        } | Select-Object -First 1
        if ($asset -and $asset.browser_download_url) {
            return @{ Tag = $rel.tag_name; Url = $asset.browser_download_url; Name = $asset.name }
        }
    } catch {
        Write-Warn "GitHub API недоступен или лимит запросов — использую проверенный релиз $fallbackTag."
    }
    return @{ Tag = $fallbackTag; Url = $fallbackUrl; Name = "strata-poly-windows-x64-932700327a247a50.zip" }
}

# =====================================================================
# MAIN
# =====================================================================
Write-Banner

$nonInteractive = ($env:NON_INTERACTIVE -eq '1')
$skipLaunch     = ($env:SKIP_LAUNCH -eq '1')
$port           = if ($env:PORT -and ($env:PORT -match '^\d+$')) { [int]$env:PORT } else { 8084 }

# --- Step 1: Hardware check ---
Write-Step "1/7" "Проверка видеокарты NVIDIA, ОЗУ и диска"
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $nvidiaSmi) {
    Write-Err "Команда nvidia-smi не найдена."
    throw "Для PolyStrata на Windows требуется видеокарта NVIDIA (RTX 20-50 серии, 8+ ГБ VRAM) и установленный драйвер NVIDIA."
}
$gpuCsv = (& nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | Select-Object -First 1).Trim()
$gpuParts = $gpuCsv.Split(',') | ForEach-Object { $_.Trim() }
$gpuName  = $gpuParts[0]
$vramMiB  = [int]$gpuParts[1]
$ccRaw    = $gpuParts[2]
$ccNum    = [double]::Parse($ccRaw, [System.Globalization.CultureInfo]::InvariantCulture)
if ($ccNum -lt 7.5) {
    Write-Warn "Обнаружена архитектура sm_$($ccRaw -replace '\.','') (< 7.5 Turing). Готовый бинарник PolyStrata CUDA 13 рассчитан на RTX 20-50 (sm_75+)."
}

$ramBytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
$ramGiB   = [math]::Round($ramBytes / 1GB, 1)
$cpuThreads = [Environment]::ProcessorCount
$polyThreads = [math]::Min([math]::Max(4, $cpuThreads - 2), 12)

Write-Ok "GPU : $gpuName ($vramMiB MiB VRAM, Compute Capability $ccRaw)"
Write-Ok "RAM : $ramGiB ГБ | Потоки для движка: $polyThreads (из $cpuThreads логических)"
if ($ramGiB -lt 15) {
    Write-Warn "Рекомендуется от 16 ГБ ОЗУ (на этом ПК $ramGiB ГБ — будет использоваться подкачка с диска)."
}

# Choose install directory
$defaultDir = if (Test-Path "D:\") { "D:\Qwen4-160E" } else { "C:\Qwen4-160E" }
if ($env:INSTALL_DIR) {
    $installDir = $env:INSTALL_DIR.Trim()
} elseif ($nonInteractive) {
    $installDir = $defaultDir
} else {
    $inputDir = Read-Host "Папка установки (Enter = $defaultDir)"
    $installDir = if ([string]::IsNullOrWhiteSpace($inputDir)) { $defaultDir } else { $inputDir.Trim() }
}
$installDir = [System.IO.Path]::GetFullPath($installDir)
New-Item -ItemType Directory -Force -Path $installDir | Out-Null

# Check free disk space
$driveLetter = $installDir.Substring(0, 1)
$psDrive = Get-PSDrive -Name $driveLetter -ErrorAction SilentlyContinue
if ($psDrive) {
    $freeGiB = [math]::Round($psDrive.Free / 1GB, 1)
    Write-Ok "Папка: $installDir (свободно на ${driveLetter}: $freeGiB ГБ)"
    if ($freeGiB -lt 27 -and -not $env:LOCAL_MODEL_DIR) {
        Write-Warn "Для полной установки нужно ~27 ГБ свободного места (модель 25.25 ГБ + движок и библиотеки ~1.5 ГБ)."
        if (-not $nonInteractive) {
            $cont = Read-Host "Продолжить всё равно? (y/N)"
            if ($cont -notmatch '^[yYдД]') { throw "Установка отменена пользователем." }
        }
    }
}

# --- Step 2: Python + isolated venv ---
Write-Step "2/7" "Подготовка изолированного Python (.venv)"
$sysPy = Ensure-Python64
Write-Ok "Системный Python: $sysPy"

$venvDir = Join-Path $installDir ".venv"
$venvPy  = Join-Path $venvDir "Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "  Создаю виртуальное окружение $venvDir..."
    & $sysPy -m venv $venvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPy)) {
        throw "Не удалось создать .venv в $venvDir"
    }
}
Write-Ok "Изолированный Python готов: $venvPy"

# --- Step 3: Download PolyStrata source + Windows CUDA binary ---
Write-Step "3/7" "Загрузка PolyStrata (веб-сервер + бинарник CUDA 13)"
$srcDir = Join-Path $installDir "polystrata-src"
$termDir = Join-Path $srcDir "terminal"
if (-not (Test-Path (Join-Path $termDir "serve\server.py"))) {
    $srcZip = Join-Path $installDir "polystrata-main.zip"
    Write-Host "  Скачиваю исходники PolyStrata (main.zip)..."
    & curl.exe -fL --retry 3 --progress-bar "https://github.com/simplexai-labs/PolyStrata/archive/refs/heads/main.zip" -o $srcZip
    if ($LASTEXITCODE -ne 0) { throw "Не удалось скачать PolyStrata main.zip" }
    $tmpExtract = Join-Path $installDir "_tmp_src"
    if (Test-Path $tmpExtract) { Remove-Item $tmpExtract -Recurse -Force }
    Expand-Archive -Path $srcZip -DestinationPath $tmpExtract -Force
    $inner = Get-ChildItem $tmpExtract -Directory | Select-Object -First 1
    if (Test-Path $srcDir) { Remove-Item $srcDir -Recurse -Force }
    Move-Item -Path $inner.FullName -Destination $srcDir
    Remove-Item $tmpExtract -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item $srcZip -Force -ErrorAction SilentlyContinue
}
Write-Ok "Исходники PolyStrata: $termDir"

$binDir = Join-Path $installDir "bin"
$polyExe = Join-Path $binDir "strata-poly.exe"
if (-not (Test-Path $polyExe)) {
    $relInfo = Resolve-PolyStrataRelease
    Write-Host "  Скачиваю бинарник PolyStrata $($relInfo.Tag) ($($relInfo.Name))..."
    $binZip = Join-Path $installDir $relInfo.Name
    & curl.exe -fL -C - --retry 5 --progress-bar $relInfo.Url -o $binZip
    if ($LASTEXITCODE -ne 0) { throw "Не удалось скачать бинарник PolyStrata." }
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    Expand-Archive -Path $binZip -DestinationPath $binDir -Force
    Remove-Item $binZip -Force -ErrorAction SilentlyContinue
}
if (-not (Test-Path $polyExe)) {
    $foundExe = Get-ChildItem $binDir -Recurse -Filter "strata-poly.exe" | Select-Object -First 1
    if ($foundExe) { $polyExe = $foundExe.FullName }
    else { throw "strata-poly.exe не найден после распаковки в $binDir" }
}
Write-Ok "Движок готов: $polyExe"

# --- Step 4: Python packages + CUDA 13 runtime wheels ---
Write-Step "4/7" "Установка Python-зависимостей и библиотек CUDA 13 (~450 МБ)"
$reqFile = Join-Path $termDir "requirements.txt"
$pipEnvOk = Join-Path $venvDir ".deps_installed_v2"
if (-not (Test-Path $pipEnvOk)) {
    & $venvPy -m pip install --upgrade pip --disable-pip-version-check -q
    if (Test-Path $reqFile) {
        Write-Host "  Устанавливаю пакеты из PolyStrata requirements.txt..."
        & $venvPy -m pip install -r $reqFile --disable-pip-version-check
        if ($LASTEXITCODE -ne 0) { throw "Ошибка установки requirements.txt" }
    } else {
        & $venvPy -m pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil colorama --disable-pip-version-check
        if ($LASTEXITCODE -ne 0) { throw "Ошибка установки базовых Python-пакетов" }
    }
    Write-Host "  Устанавливаю NVIDIA CUDA 13 runtime (cublas64_13.dll + cudart64_13.dll)..."
    & $venvPy -m pip install "nvidia-cublas==13.0.2.14" "nvidia-cuda-runtime==13.0.96" --disable-pip-version-check
    if ($LASTEXITCODE -ne 0) { throw "Ошибка установки nvidia-cublas / nvidia-cuda-runtime" }
    Set-Content -Path $pipEnvOk -Value "ok" -Encoding ASCII
}

# Locate CUDA 13 DLL folders inside .venv
$nvRoot = Join-Path $venvDir "Lib\site-packages\nvidia"
$libDirs = @()
if (Test-Path $nvRoot) {
    $dllFiles = Get-ChildItem $nvRoot -Recurse -Include "cublas64_13.dll", "cudart64_13.dll" -ErrorAction SilentlyContinue
    $libDirs = @($dllFiles | ForEach-Object { $_.DirectoryName } | Select-Object -Unique)
}
if ($libDirs.Count -eq 0) {
    throw "Не найдены cublas64_13.dll / cudart64_13.dll внутри $nvRoot"
}
Write-Ok "CUDA 13 DLL найдены: $($libDirs -join '; ')"

# --- Step 5: Download Qwen4-35B-A3B Guillotine 160E v2 from Hugging Face ---
Write-Step "5/7" "Скачивание модели Qwen4-35B-A3B Guillotine 160E v2 (25.25 ГБ)"
$modelsDir = Join-Path $installDir "models\Qwen4-160E-v2"
New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null

$hfBase = "https://huggingface.co/shpongleholic/Qwen4-35B-A3B-Guillotine-160E-GGUF/resolve/main"
$fCore   = "Qwen4-35B-A3B-Guillotine-160E-UD-IQ4_XS-00001-of-00002.gguf"
$fEngram = "Qwen4-35B-A3B-Guillotine-160E-UD-IQ4_XS-00002-of-00002.gguf"
$fProf   = "Qwen4-35B-A3B-Guillotine-160E-UD-IQ4_XS.prof"

$szCore   = 13733306592L
$szEngram = 11520258240L
$szProf   = 73254L

$pCore   = Join-Path $modelsDir $fCore
$pEngram = Join-Path $modelsDir $fEngram
$pProf   = Join-Path $modelsDir $fProf

# Optional local model directory reuse (for offline / fast re-install)
if ($env:LOCAL_MODEL_DIR -and (Test-Path $env:LOCAL_MODEL_DIR)) {
    Write-Host "  Использую локальные файлы из $env:LOCAL_MODEL_DIR..."
    foreach ($pair in @(
        @($fCore, $pCore, $szCore),
        @($fEngram, $pEngram, $szEngram),
        @($fProf, $pProf, $szProf)
    )) {
        $src = Join-Path $env:LOCAL_MODEL_DIR $pair[0]
        if ((Test-Path $src) -and ((Get-Item $src).Length -eq $pair[2]) -and -not (Test-Path $pair[1])) {
            $mode = Link-Or-Copy $src $pair[1]
            Write-Ok "$($pair[0]) подключён локально ($mode)"
        }
    }
}

# Optional reuse of existing 11.52 GB Engram 00002-of-00002.gguf
$engramSrc = $env:ENGRAM_PATH
if ((-not $engramSrc) -and (-not (Test-Path $pEngram)) -and (-not $nonInteractive)) {
    Write-Host "  Если у вас уже скачан файл Engram (00002-of-00002.gguf на 11.52 ГБ от стоковой Qwen4 или v1)," -ForegroundColor Gray
    Write-Host "  можно указать путь к нему и не скачивать 11.52 ГБ повторно." -ForegroundColor Gray
    $ans = Read-Host "Путь к существующему 00002-of-00002.gguf (Enter = скачать с Hugging Face)"
    if (-not [string]::IsNullOrWhiteSpace($ans)) {
        $engramSrc = $ans.Trim().Trim('"')
    }
}
if ($engramSrc -and (Test-Path $engramSrc) -and -not (Test-Path $pEngram)) {
    if ((Get-Item $engramSrc).Length -eq $szEngram) {
        $mode = Link-Or-Copy $engramSrc $pEngram
        Write-Ok "Engram подключён из $engramSrc ($mode) — сэкономлено 11.52 ГБ!"
    } else {
        Write-Warn "Указанный файл Engram имеет другой размер ($( (Get-Item $engramSrc).Length ) != $szEngram), скачиваю с Hugging Face."
    }
}

Download-WithResume "$hfBase/$fProf"   $pProf   $szProf   "Профиль горячих экспертов v2 (.prof)"
Download-WithResume "$hfBase/$fCore"   $pCore   $szCore   "Ядро модели Qwen4 160E v2 (00001-of-00002.gguf)"
Download-WithResume "$hfBase/$fEngram" $pEngram $szEngram "Таблица Engram (00002-of-00002.gguf)"

# --- Step 6: Extract Qwen4 tokenizer directly from GGUF ---
Write-Step "6/7" "Извлечение токенизатора Qwen 4 из GGUF"
$packDir = Join-Path $installDir "pack"
$tokDir  = Join-Path $packDir "tokenizer"
$tokTool = Join-Path $termDir "tools\strata_tokenizer.py"
if (-not (Test-Path (Join-Path $tokDir "vocab.json"))) {
    & $venvPy $tokTool --gguf $pCore --out $packDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $tokDir "vocab.json"))) {
        throw "Не удалось извлечь токенизатор через strata_tokenizer.py"
    }
}
Write-Ok "Токенизатор готов: $tokDir"

# --- Step 7: Write configs and ready-to-click launchers ---
Write-Step "7/7" "Создание конфигов и ярлыков запуска"
$logsDir = Join-Path $installDir "logs"
New-Item -ItemType Directory -Force -Path $logsDir | Out-Null

# Small wrapper script to launch serve.server from polystrata-src\terminal
$runnerPy = Join-Path $installDir "run_poly_server.py"
$runnerCode = @"
import os
import runpy
import sys

POLY_TERM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "polystrata-src", "terminal")
if POLY_TERM not in sys.path:
    sys.path.insert(0, POLY_TERM)

sys.argv = ["serve.server"] + sys.argv[1:]
runpy.run_module("serve.server", run_name="__main__")
"@
Write-Utf8NoBom $runnerPy $runnerCode

# Safe tuned args for Qwen4 160E v2 (NO --tail-skip! Dedicated v2 .prof!)
$vramReserve = if ($vramMiB -le 9000) { "640" } else { "512" }
$vocCyr = Join-Path $termDir "data\draft_vocab_cyrillic.bin"

$baseArgs = @(
    "--model", $pCore,
    "--vram-pool",
    "--expert-profile", $pProf,
    "--ple-direct",
    "--prompt-int8",
    "--stage-ring", "1",
    "--stage-next", "1",
    "--draft-head-q4",
    "--expert-swaps", "64",
    "--vram-reserve-mib", $vramReserve,
    "--threads", "$polyThreads"
)
if (Test-Path $vocCyr) {
    $baseArgs += @("--draft-vocab-file", $vocCyr)
}
# On >= 24 GB RAM keep all remaining experts mapped; on 16 GB PCs let PolyStrata auto-budget RAM
if ($ramGiB -ge 23.5) {
    $baseArgs += @("--ram-experts-mib", "-1")
}

$polyEnv = [ordered]@{
    "STRATA_QWEN4_PLE_AHEAD"          = "1"
    "STRATA_POLY_GR_FUSED"            = "1"
    "STRATA_EXPERIMENT_DOWN_MULTIROW" = "1"
    "STRATA_POLY_STREAM_STAGE"        = "1"
    "STRATA_POLY_THIN_PREFILL"        = "1"
}
if ($ccRaw -eq "7.5") {
    $polyEnv["STRATA_SM75_PERF"] = "1"
}

$cfg32k = [ordered]@{
    exe          = $polyExe
    args         = ($baseArgs + @("--max-context", "32768", "--kv", "q8_0"))
    cwd          = $termDir
    tokenizer    = $tokDir
    model_name   = "qwen4-160e-v2"
    display_name = "Qwen4-35B-A3B Guillotine 160E v2 (Lossless 32K)"
    arch         = "qwen4exp"
    log          = (Join-Path $logsDir "strata-160e-32k.log")
    lib_dirs     = $libDirs
    port         = $port
    open_browser = $true
    env          = $polyEnv
}
$cfg32kPath = Join-Path $installDir "cfg_lossless_32k.json"
Write-Utf8NoBom $cfg32kPath ($cfg32k | ConvertTo-Json -Depth 6)

$cfg128k = [ordered]@{
    exe          = $polyExe
    args         = ($baseArgs + @("--max-context", "131072", "--kv", "q4_0", "--kv-block-cache", "4096", "--kv-block-stage-above", "16384"))
    cwd          = $termDir
    tokenizer    = $tokDir
    model_name   = "qwen4-160e-v2-128k"
    display_name = "Qwen4-35B-A3B Guillotine 160E v2 (Long 128K)"
    arch         = "qwen4exp"
    log          = (Join-Path $logsDir "strata-160e-128k.log")
    lib_dirs     = $libDirs
    port         = $port
    open_browser = $true
    env          = $polyEnv
}
$cfg128kPath = Join-Path $installDir "cfg_long_128k.json"
Write-Utf8NoBom $cfg128kPath ($cfg128k | ConvertTo-Json -Depth 6)

$libPathJoined = ($libDirs -join ';')

function Write-LauncherBat([string]$BatPath, [string]$Title, [string]$CfgFile, [string]$ModelId) {
    $bat = @"
@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
set "HTTP_PROXY="
set "HTTPS_PROXY="
set "ALL_PROXY="
set "http_proxy="
set "https_proxy="
set "all_proxy="
set "NO_PROXY=*"
set "PATH=$libPathJoined;%PATH%"
title $Title
echo =================================================================
echo   $Title
echo   Экспериментальная версия. Проверяйте ответы и команды перед запуском.
echo   Web UI     : http://127.0.0.1:$port/
echo   OpenAI API : http://127.0.0.1:$port/v1
echo   Model ID   : $ModelId
echo   Остановка  : закройте это окно или нажмите Ctrl+C
echo =================================================================
cd /d "$termDir"
"$venvPy" "$runnerPy" --engine strata --config "$CfgFile" --port $port --offline
taskkill /F /IM strata-poly.exe >nul 2>nul
pause
"@
    Write-Utf8NoBom $BatPath $bat
}

$bat32k  = Join-Path $installDir "Start-Qwen4-160E-v2.bat"
$bat128k = Join-Path $installDir "Start-Qwen4-160E-v2-128K.bat"
Write-LauncherBat $bat32k  "Qwen4-35B-A3B Guillotine 160E v2 - PolyStrata Lossless 32K" $cfg32kPath $cfg32k.model_name
Write-LauncherBat $bat128k "Qwen4-35B-A3B Guillotine 160E v2 - PolyStrata Long 128K"     $cfg128kPath $cfg128k.model_name

# Create Desktop shortcut (best-effort, non-fatal)
try {
    $desktop = [Environment]::GetFolderPath('Desktop')
    if ($desktop -and (Test-Path $desktop) -and -not $nonInteractive) {
        $ws = New-Object -ComObject WScript.Shell
        $sc = $ws.CreateShortcut((Join-Path $desktop "Qwen4 160E v2 (PolyStrata).lnk"))
        $sc.TargetPath = $bat32k
        $sc.WorkingDirectory = $installDir
        $sc.Description = "Launch Qwen4-35B-A3B Guillotine 160E v2 on PolyStrata"
        $sc.Save()
        Write-Ok "Создан ярлык на рабочем столе: Qwen4 160E v2 (PolyStrata)"
    }
} catch {}

Write-Host ""
Write-Host "=================================================================" -ForegroundColor Green
Write-Host "  ГОТОВО! Установка завершена в: $installDir" -ForegroundColor Green
Write-Host "  Запуск 32K (Lossless): $bat32k" -ForegroundColor Yellow
Write-Host "  Запуск 128K (Long)   : $bat128k" -ForegroundColor Yellow
Write-Host "  OpenAI API           : http://127.0.0.1:$port/v1" -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Green
Write-Host ""

if (-not $skipLaunch) {
    $doRun = $true
    if (-not $nonInteractive) {
        $ansRun = Read-Host "Запустить Qwen4 160E v2 прямо сейчас? (Y/n)"
        if ($ansRun -match '^[nNнН]') { $doRun = $false }
    }
    if ($doRun) {
        Start-Process -FilePath $bat32k -WorkingDirectory $installDir
    }
}
