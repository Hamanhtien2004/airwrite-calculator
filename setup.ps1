$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$toolsDir = Join-Path $PSScriptRoot '.runtime'
$uvExe = Join-Path $toolsDir 'uv\uv.exe'
New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null
if (-not (Test-Path -LiteralPath $uvExe)) {
    $uvArchive = Join-Path $toolsDir 'uv.zip'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://releases.astral.sh/github/uv/releases/download/0.13.14/uv-x86_64-pc-windows-msvc.zip' -OutFile $uvArchive
    Expand-Archive -LiteralPath $uvArchive -DestinationPath (Join-Path $toolsDir 'uv') -Force
}
$env:UV_PYTHON_INSTALL_DIR = Join-Path $toolsDir 'python'
$env:UV_CACHE_DIR = Join-Path $toolsDir 'cache'
& $uvExe python install 3.9.18 --no-bin
if ($LASTEXITCODE -ne 0) { throw 'Khong tai duoc Python 3.9.18.' }
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    & $uvExe venv .venv --python 3.9.18
    if ($LASTEXITCODE -ne 0) { throw 'Khong tao duoc moi truong ao.' }
}
& $uvExe pip install --python '.venv\Scripts\python.exe' -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Khong cai duoc thu vien.' }
Write-Host 'Da cai xong. Mo run.cmd de chay ung dung.' -ForegroundColor Green
