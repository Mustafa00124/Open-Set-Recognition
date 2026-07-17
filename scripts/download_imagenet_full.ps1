param(
    [string]$TargetDir = "F:\imagenet",
    [string]$RepoDir = "H:\OpenSetRecognition_By_Siddiqui"
)

$ErrorActionPreference = "Stop"

$LogDir = Join-Path $RepoDir "logs"
$RunId = Get-Date -Format "yyyyMMdd_HHmmss"
$MainLog = Join-Path $LogDir "imagenet_full_download_$RunId.log"
$StatusLog = Join-Path $LogDir "imagenet_full_download_status_$RunId.log"
$ErrorLog = Join-Path $LogDir "imagenet_full_download_error_$RunId.log"
$MarkerFile = Join-Path $LogDir "imagenet_latest_download_logs.txt"
$KaggleExe = Join-Path $env:APPDATA "Python\Python310\Scripts\kaggle.exe"
$TokenFile = Join-Path $env:USERPROFILE ".kaggle\access_token"
$ZipPath = Join-Path $TargetDir "imagenet-object-localization-challenge.zip"

New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

@"
main_log=$MainLog
status_log=$StatusLog
error_log=$ErrorLog
target_dir=$TargetDir
zip_path=$ZipPath
started_at=$(Get-Date -Format o)
"@ | Set-Content -Path $MarkerFile

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Write-Host $line
    Add-Content -Path $MainLog -Value $line
}

function Write-Status {
    param([string]$Phase)
    $zipSize = 0
    $zipWrite = "missing"
    if (Test-Path $ZipPath) {
        $item = Get-Item $ZipPath
        $zipSize = $item.Length
        $zipWrite = $item.LastWriteTime.ToString("o")
    }
    $drive = Get-PSDrive -Name F
    $proc = Get-CimInstance Win32_Process |
        Where-Object { $_.CommandLine -match "imagenet-object-localization|kaggle.exe" } |
        Select-Object -First 5 ProcessId, Name, CommandLine
    $procSummary = if ($proc) {
        ($proc | ForEach-Object { "$($_.ProcessId):$($_.Name)" }) -join ", "
    } else {
        "none"
    }
    $line = "[{0}] phase={1} zip_bytes={2} zip_last_write={3} F_free_bytes={4} processes={5}" -f `
        (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Phase, $zipSize, $zipWrite, $drive.Free, $procSummary
    Add-Content -Path $StatusLog -Value $line
    Write-Host $line
}

function Start-HourlyStatusJob {
    Start-Job -ArgumentList $StatusLog, $ZipPath -ScriptBlock {
        param($StatusLog, $ZipPath)
        while ($true) {
            try {
                $zipSize = 0
                $zipWrite = "missing"
                if (Test-Path $ZipPath) {
                    $item = Get-Item $ZipPath
                    $zipSize = $item.Length
                    $zipWrite = $item.LastWriteTime.ToString("o")
                }
                $drive = Get-PSDrive -Name F
                $line = "[{0}] hourly zip_bytes={1} zip_last_write={2} F_free_bytes={3}" -f `
                    (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $zipSize, $zipWrite, $drive.Free
                Add-Content -Path $StatusLog -Value $line
            } catch {
                Add-Content -Path $StatusLog -Value ("[{0}] hourly_monitor_error={1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $_.Exception.Message)
            }
            Start-Sleep -Seconds 3600
        }
    }
}

try {
    Write-Log "Starting full ImageNet download from scratch."
    Write-Log "Target: $TargetDir"
    Write-Log "Main log: $MainLog"
    Write-Log "Status log: $StatusLog"
    Write-Log "Error log: $ErrorLog"

    if (-not (Test-Path $KaggleExe)) {
        throw "Kaggle executable not found: $KaggleExe"
    }
    if (-not (Test-Path $TokenFile)) {
        throw "Kaggle access token file not found: $TokenFile"
    }

    $env:KAGGLE_API_TOKEN = (Get-Content $TokenFile -Raw).Trim()
    Write-Status "before_download"

    $job = Start-HourlyStatusJob
    try {
        & $KaggleExe competitions download -c imagenet-object-localization-challenge -p $TargetDir 2>&1 |
            ForEach-Object {
                $line = $_.ToString()
                Write-Host $line
                Add-Content -Path $MainLog -Value $line
            }
        $exitCode = $LASTEXITCODE
    } finally {
        if ($job) {
            Stop-Job $job -ErrorAction SilentlyContinue
            Remove-Job $job -Force -ErrorAction SilentlyContinue
        }
    }

    Write-Status "after_download"
    Write-Log "Kaggle exit code: $exitCode"
    if ($exitCode -ne 0) {
        throw "Kaggle command exited with code $exitCode"
    }

    python -c "import zipfile, pathlib; p=pathlib.Path(r'$ZipPath'); print('zip_size', p.stat().st_size if p.exists() else 'missing'); print('is_zipfile', zipfile.is_zipfile(p))" 2>&1 |
        ForEach-Object {
            $line = $_.ToString()
            Write-Host $line
            Add-Content -Path $MainLog -Value $line
        }

    Write-Log "Download command completed."
} catch {
    $msg = "[{0}] ERROR: {1}`n{2}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $_.Exception.Message, $_.ScriptStackTrace
    Write-Host $msg
    Add-Content -Path $ErrorLog -Value $msg
    Add-Content -Path $MainLog -Value $msg
    Write-Status "error"
    exit 1
}
