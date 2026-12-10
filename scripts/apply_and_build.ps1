<#
.SYNOPSIS
    Reproducibly clones ggml-org/llama.cpp at base commit 7b9a6d7 (b13098),
    applies the Qwen4-35B-A3B 8GB Turbo patches, and builds llama-server.exe with CUDA.

.EXAMPLE
    .\scripts\apply_and_build.ps1 -WorkDir D:\AI\llama-qwen4-build -CudaArch 75-real
#>
[CmdletBinding()]
param(
    [string]$WorkDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'build-llama'),
    [string]$CudaArch = '75-real',
    [string]$BaseCommit = '7b9a6d7',
    [int]$Jobs = 6
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$patchFile = Join-Path $repoRoot 'patches\qwen4-turbo-b13098.patch'
$pleHeader = Join-Path $repoRoot 'src\llama-ple-cache.h'
$pleSource = Join-Path $repoRoot 'src\llama-ple-cache.cpp'

if (-not (Test-Path $WorkDir)) {
    Write-Host "[1/4] Cloning ggml-org/llama.cpp into $WorkDir ..." -ForegroundColor Cyan
    git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git $WorkDir
    if ($LASTEXITCODE -ne 0) { throw 'git clone failed' }
}

Push-Location $WorkDir
try {
    Write-Host "[2/4] Checking out base commit $BaseCommit ..." -ForegroundColor Cyan
    git checkout $BaseCommit
    if ($LASTEXITCODE -ne 0) { throw "git checkout $BaseCommit failed" }

    Write-Host "[3/4] Installing Direct Engram IOCP cache + applying Turbo patch ..." -ForegroundColor Cyan
    Copy-Item -LiteralPath $pleHeader -Destination (Join-Path $WorkDir 'src\llama-ple-cache.h') -Force
    Copy-Item -LiteralPath $pleSource -Destination (Join-Path $WorkDir 'src\llama-ple-cache.cpp') -Force

    git apply --check $patchFile 2>$null
    if ($LASTEXITCODE -eq 0) {
        git apply $patchFile
        if ($LASTEXITCODE -ne 0) { throw 'git apply failed' }
    } else {
        Write-Host 'Patch already applied or working tree modified; skipping git apply.' -ForegroundColor Yellow
    }

    Write-Host "[4/4] Configuring & building llama-server (CUDA arch=$CudaArch) ..." -ForegroundColor Cyan
    $buildDir = "build-sm$($CudaArch -replace '[^0-9]','')"
    cmake -B $buildDir -G Ninja `
        -DCMAKE_BUILD_TYPE=Release `
        -DGGML_CUDA=ON `
        "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch" `
        -DGGML_CUDA_FA=ON `
        -DGGML_CUDA_FA_ALL_QUANTS=OFF `
        '-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16' `
        -DGGML_NATIVE=ON `
        -DLLAMA_OPENSSL=OFF `
        -DLLAMA_BUILD_TESTS=OFF `
        -DLLAMA_BUILD_EXAMPLES=OFF `
        -DLLAMA_BUILD_SERVER=ON `
        -DGGML_BUILD_TESTS=OFF
    if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }

    cmake --build $buildDir --target llama-server -j $Jobs
    if ($LASTEXITCODE -ne 0) { throw 'cmake build failed' }

    Write-Host "Build succeeded! Binaries in: $(Join-Path $WorkDir "$buildDir\bin")" -ForegroundColor Green
}
finally {
    Pop-Location
}
