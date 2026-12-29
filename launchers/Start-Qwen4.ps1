[CmdletBinding()]
param(
    [string]$RootDir = $PSScriptRoot,
    [string]$ModelPath = '',
    [string]$ProjectorPath = '',
    [string]$LoraPath = '',
    [ValidateRange(0.0, 2.0)]
    [double]$LoraScale = 1.0,
    [int]$Port = 8083,
    [switch]$NoBrowser,
    [switch]$WaitForReady,
    [switch]$NoVision,
    [switch]$KeepReasoning,
    [int]$LauncherProcessId = 0,
    [ValidateSet(4096, 8192, 16384, 32768, 65536, 131072)]
    [int]$ContextSize = 32768,
    [ValidateSet('auto', 'q8_0', 'q4_0')]
    [string]$KvType = 'auto',
    [ValidateRange(-1, 16384)]
    [int]$MoeCacheMiB = -1,
    [ValidateRange(0.0, 1.0)]
    [double]$MoeCacheCpuShare = 0.72,
    [ValidateRange(0, 41)]
    [int]$NCpuMoe = 33,
    [ValidateSet(0, 128, 256, 512)]
    [int]$UBatch = 0,
    [ValidateRange(1, 32)]
    [int]$Threads = 6,
    [ValidateRange(1, 32)]
    [int]$ThreadsBatch = 8,
    [ValidateRange(0, 4)]
    [int]$MtpDraftMax = 3,
    [ValidateRange(0, 4096)]
    [int]$PleCacheMiB = 320,
    [ValidateRange(1, 64)]
    [int]$PleCacheQD = 32,
    [switch]$Repeatable
)

$ErrorActionPreference = 'Stop'
if ($Repeatable) {
    # Match the small, text-only comparison setup. Request sampling can override server defaults.
    $ContextSize = 4096
    $KvType = 'q8_0'
    $UBatch = 128
    $Threads = 6
    $ThreadsBatch = 8
    $NCpuMoe = 33
    $MoeCacheMiB = 128
    $MoeCacheCpuShare = 0
    $MtpDraftMax = 0
    $NoVision = $true
    $KeepReasoning = $true
    $env:LLAMA_MOE_MRI = '0'
    $env:LLAMA_PLE_CACHE_MIB = '64'
    $env:LLAMA_PLE_CACHE_QD = '32'
}
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)

$root = $RootDir
$exe = Join-Path $root 'bin\llama-server.exe'
$model = if ($ModelPath) { $ModelPath } else { Join-Path $root 'models\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf' }
$engram = $model -replace '00001-of-00002\.gguf$', '00002-of-00002.gguf'
$projector = if ($ProjectorPath) { $ProjectorPath } else { Join-Path $root 'models\mmproj-BF16.gguf' }
$address = 'http://127.0.0.1:' + $Port

$env:TEMP = Join-Path $root 'temp'
$env:TMP = $env:TEMP
$env:CUDA_CACHE_PATH = Join-Path $root 'cache\cuda'
$env:HF_HOME = Join-Path $root 'cache\huggingface'
$env:CUDA_MODULE_LOADING = 'EAGER'
if (-not $env:LLAMA_PLE_CACHE_MIB) { $env:LLAMA_PLE_CACHE_MIB = [string]$PleCacheMiB }
if (-not $env:LLAMA_PLE_CACHE_QD)  { $env:LLAMA_PLE_CACHE_QD  = [string]$PleCacheQD }

foreach ($variable in @('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy')) {
    [Environment]::SetEnvironmentVariable($variable, $null, 'Process')
}
$env:NO_PROXY = '*'
[System.Net.WebRequest]::DefaultWebProxy = $null

function Test-Qwen4Ready {
    try {
        $health = Invoke-RestMethod -Uri ($address + '/health') -TimeoutSec 2
        return ($health.status -eq 'ok')
    }
    catch { return $false }
}

function Wait-Qwen4Ready {
    $deadline = [DateTime]::UtcNow.AddMinutes(8)
    while ([DateTime]::UtcNow -lt $deadline) {
        if ($LauncherProcessId -gt 0 -and -not (Get-Process -Id $LauncherProcessId -ErrorAction SilentlyContinue)) {
            return $false
        }
        if (Test-Qwen4Ready) { return $true }
        Start-Sleep -Seconds 1
    }
    return $false
}

function Get-FreeVramMiB {
    try {
        $raw = & nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -eq 0 -and $raw) {
            $val = [int](($raw | Select-Object -First 1).Trim())
            if ($val -gt 1024) { return $val }
        }
    } catch {}
    return 6800
}

if ($WaitForReady) {
    if ((Wait-Qwen4Ready) -and -not $NoBrowser) { Start-Process $address }
    exit 0
}

$effectiveKv = if ($KvType -eq 'auto') {
    if ($ContextSize -ge 65536) { 'q4_0' } else { 'q8_0' }
} else {
    $KvType
}

$effectiveUBatch = if ($UBatch -gt 0) {
    $UBatch
} else {
    if ($ContextSize -ge 131072) { 256 } else { 512 }
}

$freeVramMiB = Get-FreeVramMiB
$effectiveMoeCache = $MoeCacheMiB
if ($MoeCacheMiB -lt 0) {
    # Empirically calibrated for Qwen4-35B-A3B UD-IQ4_XS on 8 GB GPUs (Windows WDDM safe)
    $kvPer32k = if ($effectiveKv -eq 'q4_0') { 275.0 } else { 505.0 }
    $kvMiB = [Math]::Ceiling($kvPer32k * ($ContextSize / 32768.0))
    $ubExtra = if ($effectiveUBatch -ge 512) { 126 } else { 0 }
    $ctxScratchExtra = if ($ContextSize -ge 131072) { 350 } elseif ($ContextSize -ge 65536) { 150 } else { 0 }
    $nonCacheMiB = 3000 + $kvMiB + $ubExtra + $ctxScratchExtra
    $wddmMarginMiB = 480
    $rawCache = $freeVramMiB - $nonCacheMiB - $wddmMarginMiB
    $rounded = [int]([Math]::Floor($rawCache / 50.0) * 50)
    $effectiveMoeCache = [Math]::Max(1024, [Math]::Min(12000, $rounded))
}

$lock = $null
$ownsLock = $false
try {
    $Host.UI.RawUI.WindowTitle = 'Qwen4-35B-A3B Turbo | ' + ($ContextSize / 1024) + 'K (' + $effectiveKv + ')'
    Write-Host 'Qwen4-35B-A3B Turbo (Direct Engram IOCP + Hybrid GPU/CPU MoE Cache + Sparse FA)' -ForegroundColor Green
    Write-Host ('Web UI: ' + $address)
    if ($effectiveMoeCache -gt 0) {
        Write-Host ('Context: ' + ($ContextSize / 1024) + 'K | KV: ' + $effectiveKv + ' | Free VRAM: ' + $freeVramMiB + ' MiB -> MoE cache: ' + $effectiveMoeCache + ' MiB (CPU share ' + ([int]($MoeCacheCpuShare * 100)) + '%) | Engram cache: ' + $env:LLAMA_PLE_CACHE_MIB + ' MiB (QD=' + $env:LLAMA_PLE_CACHE_QD + ') | ubatch: ' + $effectiveUBatch)
    } else {
        Write-Host ('Context: ' + ($ContextSize / 1024) + 'K | KV: ' + $effectiveKv + ' | Static -ncmoe ' + $NCpuMoe + '/40 | Engram cache: ' + $env:LLAMA_PLE_CACHE_MIB + ' MiB')
    }

    foreach ($directory in @($env:TEMP, $env:CUDA_CACHE_PATH, $env:HF_HOME, (Join-Path $root 'logs'))) {
        New-Item -ItemType Directory -Path $directory -Force | Out-Null
    }
    foreach ($file in @($exe, $model)) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw ('Missing file: ' + $file) }
    }
    if ($engram -ne $model -and -not (Test-Path -LiteralPath $engram -PathType Leaf)) {
        throw ('Missing Engram split file: ' + $engram)
    }

    $lock = New-Object System.Threading.Mutex($false, 'Local\Qwen4TurboLauncher')
    try { $ownsLock = $lock.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $ownsLock = $true }

    $listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
    if ($listeners.Count -gt 0) {
        if ($Repeatable) { throw ('Port ' + $Port + ' is busy. Stop the previous server before starting -Repeatable.') }
        $server = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $listeners[0].OwningProcess)
        if ($server.ExecutablePath -ine $exe) {
            throw ('Port ' + $Port + ' is already used by another program.')
        }
        Write-Host 'Qwen4-35B-A3B is already running. Waiting for readiness...'
        if (-not (Wait-Qwen4Ready)) { throw 'Server did not become ready within 8 minutes.' }
        if (-not $NoBrowser) { Start-Process $address }
        exit 0
    }
    if (-not $ownsLock) { throw 'Another local model instance is already holding the launcher lock.' }

    $log = Join-Path $root ('logs\Qwen4-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
    $batchSize = if ($Repeatable) { '128' } else { '512' }
    $temperature = if ($Repeatable) { '0' } else { '1.0' }
    $serverArgs = @(
        '-m', $model,
        '--alias', 'Qwen4-35B-A3B',
        '--load-mode', 'none',
        '--lazy-mode', 'on',
        '-ot', 'per_layer_token_embd=CPU',
        '-ngl', '99',
        '--fit', 'off',
        '-fa', 'on',
        '-c', [string]$ContextSize,
        '-np', '1',
        '-ctk', $effectiveKv,
        '-ctv', $effectiveKv,
        '-b', $batchSize,
        '-ub', [string]$effectiveUBatch,
        '-t', [string]$Threads,
        '-tb', [string]$ThreadsBatch,
        '--jinja',
        '--temp', $temperature,
        '--top-p', '0.95',
        '--top-k', '20',
        '--min-p', '0.0',
        '--host', '127.0.0.1',
        '--port', [string]$Port,
        '--log-file', $log
    )

    if (-not $KeepReasoning) {
        $serverArgs += '--no-reasoning-preserve'
    }

    if ($effectiveMoeCache -gt 0) {
        if ($Repeatable) {
            Write-Host 'Comparison profile: 4K text only, MTP off, temperature 0, seed 101. Check client settings.'
            $serverArgs += @('-ncmoe', [string]$NCpuMoe, '--spec-type', 'none', '--cache-ram', '0', '--slots', '--seed', '101')
        } else {
            $serverArgs += '-cmoe'
            if ($MoeCacheCpuShare -gt 0) {
                Write-Warning 'Hybrid MoE cache can affect repeatability. For comparison tests restart with -Repeatable.'
            }
        }
        $serverArgs += @('--moe-cache-mib', [string]$effectiveMoeCache)
        $serverArgs += @('--moe-cache-cpu-share', $MoeCacheCpuShare.ToString([System.Globalization.CultureInfo]::InvariantCulture))
    } else {
        $serverArgs += @('-ncmoe', [string]$NCpuMoe)
    }

    if ($MtpDraftMax -gt 0) {
        $serverArgs += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', [string]$MtpDraftMax)
    }

    if (-not $NoVision -and (Test-Path -LiteralPath $projector -PathType Leaf)) {
        $serverArgs += @('--mmproj', $projector, '--no-mmproj-offload')
    }

    if ($LoraPath -and (Test-Path -LiteralPath $LoraPath -PathType Leaf)) {
        if ([Math]::Abs($LoraScale - 1.0) -lt 1e-6) {
            $serverArgs += @('--lora', $LoraPath)
        } else {
            # llama.cpp splits --lora-scaled on ':', so make path relative to $root (avoiding 'D:\' drive colon)
            $relLora = $LoraPath
            if ($LoraPath.StartsWith($root, [System.StringComparison]::OrdinalIgnoreCase)) {
                $relLora = $LoraPath.Substring($root.Length).TrimStart('\', '/')
            }
            if ($relLora -match ':') {
                Write-Warning "Cannot pass absolute Windows drive path to --lora-scaled (colon conflict); loading at scale 1.0 via --lora."
                $serverArgs += @('--lora', $LoraPath)
            } else {
                $scaleStr = ([string]$LoraScale).Replace(',', '.')
                $serverArgs += @('--lora-scaled', ($relLora + ':' + $scaleStr))
            }
        }
        Write-Host ('LoRA adapter: ' + $LoraPath + ' (scale=' + $LoraScale + ')') -ForegroundColor Cyan
    }

    Write-Host 'Loading model (Direct Engram IOCP + Hybrid GPU/CPU MoE Cache)...'
    Write-Host ('Log: ' + $log)

    if (-not $NoBrowser) {
        $watcherArgs = '-NoProfile -ExecutionPolicy Bypass -File "' + $PSCommandPath + '" -WaitForReady -Port ' + $Port + ' -LauncherProcessId ' + $PID
        Start-Process -FilePath (Join-Path $PSHOME 'powershell.exe') -ArgumentList $watcherArgs -WindowStyle Hidden | Out-Null
    }

    Set-Location -LiteralPath $root
    & $exe @serverArgs
    if ($LASTEXITCODE -ne 0) { throw ('Server exited with code ' + $LASTEXITCODE + '. Log: ' + $log) }
}
catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
finally {
    if ($ownsLock -and $lock) { $lock.ReleaseMutex() }
    if ($lock) { $lock.Dispose() }
}
