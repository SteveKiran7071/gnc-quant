<#
.SYNOPSIS
    Switch the live GNC-Quant pod on kiran between PAPER and LIVE trading in a single command.

.EXAMPLE
    # 1) Day-1 live verification (prompts securely for AK... live keys if secret not yet created):
    .\scripts\switch-trading-mode.ps1 -Mode live -DryRun

.EXAMPLE
    # 2) Arm real-money live trading with a hard $85 equity floor (Cash/PDT guards auto-enabled):
    .\scripts\switch-trading-mode.ps1 -Mode live -EquityFloor 85

.EXAMPLE
    # 3) Instant one-command rollback to paper trading:
    .\scripts\switch-trading-mode.ps1 -Mode paper
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("paper", "live")]
    [string]$Mode,

    [switch]$DryRun,

    [double]$EquityFloor = 85.0,

    [ValidateSet("auto", "cash", "margin")]
    [string]$AccountType = "auto",

    [switch]$UpdateCredentials,

    [string]$SshHost = "kookie@7071.duckdns.org",
    [int]$SshPort = 7071,
    [string]$Namespace = "trading"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PaperManifest = Join-Path $RepoRoot "k8s\deployment.yaml"
$LiveTemplate = Join-Path $RepoRoot "k8s\deployment.live.example.yaml"

function Read-PlainSecret([string]$PromptText) {
    $sec = Read-Host -Prompt $PromptText -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
    try {
        return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr).Trim()
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
}

function Invoke-KiranSsh([string]$RemoteCmd, [string]$StdinText = $null) {
    if ($null -ne $StdinText) {
        $StdinText | & ssh -o BatchMode=yes -p $SshPort $SshHost $RemoteCmd
    }
    else {
        & ssh -o BatchMode=yes -p $SshPort $SshHost $RemoteCmd
    }
    if ($LASTEXITCODE -ne 0) {
        throw "SSH command failed with exit code $LASTEXITCODE."
    }
}

if ($Mode -eq "paper") {
    Write-Host "Switching GNC-Quant on kiran -> PAPER mode..." -ForegroundColor Cyan
    $yaml = Get-Content -Path $PaperManifest -Raw
    if ($DryRun) {
        $yaml = [regex]::Replace($yaml, '(?m)^(\s*)(-\s*"--full-universe")', "`${1}- `"--dry-run`"`n`${1}`${2}")
    }
    Invoke-KiranSsh -RemoteCmd "kubectl apply -f - && kubectl -n $Namespace rollout restart deploy/gnc-quant-trader && kubectl -n $Namespace rollout status deploy/gnc-quant-trader --timeout=120s" -StdinText $yaml
    Write-Host "GNC-Quant is now running in PAPER mode on kiran." -ForegroundColor Green
    exit 0
}

# --- LIVE MODE ---
if ($EquityFloor -lt 0) {
    throw "EquityFloor must be >= 0."
}

$secretName = "alpaca-live-credentials"
& ssh -o BatchMode=yes -p $SshPort $SshHost "kubectl -n $Namespace get secret $secretName >/dev/null 2>&1"
$secretExists = ($LASTEXITCODE -eq 0)

if (-not $secretExists -or $UpdateCredentials) {
    Write-Host "Configuring k8s Secret '$Namespace/$secretName' (input hidden, never saved to disk)..." -ForegroundColor Yellow
    $apiKey = Read-PlainSecret "Enter Alpaca LIVE API Key (AK...)"
    $secretKey = Read-PlainSecret "Enter Alpaca LIVE Secret Key"
    if (-not $apiKey.StartsWith("AK")) {
        throw "Refusing to store non-live key in $secretName (expected Alpaca Live key starting with 'AK')."
    }
    if ([string]::IsNullOrWhiteSpace($secretKey)) {
        throw "ALPACA_SECRET_KEY cannot be empty."
    }
    $b64Key = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($apiKey))
    $b64Sec = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($secretKey))
    $secretYaml = @"
apiVersion: v1
kind: Secret
metadata:
  name: $secretName
  namespace: $Namespace
type: Opaque
data:
  ALPACA_API_KEY: $b64Key
  ALPACA_SECRET_KEY: $b64Sec
"@
    Invoke-KiranSsh -RemoteCmd "kubectl apply -f -" -StdinText $secretYaml
    Write-Host "Secret '$Namespace/$secretName' saved on kiran." -ForegroundColor Green
}

if (-not $DryRun) {
    Write-Host ""
    Write-Host "WARNING: You are arming REAL-MONEY LIVE TRADING on kiran!" -ForegroundColor Red
    Write-Host "  - Account Type:        $AccountType (Cash GFV + PDT guards enabled)" -ForegroundColor Yellow
    Write-Host "  - Hard Equity Floor:   `$$EquityFloor" -ForegroundColor Yellow
    Write-Host "  - Secret:              $Namespace/$secretName" -ForegroundColor Yellow
    $confirm = Read-Host "Type LIVE to proceed (anything else aborts)"
    if ($confirm.Trim() -ne "LIVE") {
        Write-Host "Aborted. No changes were made on kiran." -ForegroundColor Cyan
        exit 1
    }
}
else {
    Write-Host "Deploying LIVE mode in DRY-RUN (zero real orders will be sent)..." -ForegroundColor Cyan
}

$liveYaml = Get-Content -Path $LiveTemplate -Raw
$liveYaml = $liveYaml.Replace("REPLACE_WITH_I_UNDERSTAND_REAL_MONEY", "I_UNDERSTAND_REAL_MONEY")
$liveYaml = [regex]::Replace(
    $liveYaml,
    '(?m)(^\s*-\s*"--min-equity-floor"\r?\n\s*-\s*)"[^"]+"',
    "`${1}`"$EquityFloor`""
)
$liveYaml = [regex]::Replace(
    $liveYaml,
    '(?m)(^\s*-\s*name:\s*ACCOUNT_TYPE\r?\n\s*value:\s*)"[^"]+"',
    "`${1}`"$AccountType`""
)
if (-not $DryRun) {
    $liveYaml = [regex]::Replace($liveYaml, '(?m)^\s*-\s*"--dry-run"\r?\n', "")
}

Invoke-KiranSsh -RemoteCmd "kubectl apply -f - && kubectl -n $Namespace rollout restart deploy/gnc-quant-trader && kubectl -n $Namespace rollout status deploy/gnc-quant-trader --timeout=120s" -StdinText $liveYaml

$modeLabel = if ($DryRun) { "LIVE (DRY-RUN)" } else { "LIVE REAL-MONEY" }
Write-Host ""
Write-Host "GNC-Quant is now running in $modeLabel mode on kiran." -ForegroundColor Green
Write-Host "Verify logs: ssh -p $SshPort $SshHost 'kubectl -n $Namespace logs deploy/gnc-quant-trader --tail=30'" -ForegroundColor DarkGray
