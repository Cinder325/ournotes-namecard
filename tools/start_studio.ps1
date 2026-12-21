$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'python_path.ps1')
$namecardRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $namecardRoot
try {
    $namecardPython = Get-NamecardPython
    & $namecardPython -B -X utf8 (Join-Path $namecardRoot 'launch_studio.py')
    if ($LASTEXITCODE -ne 0) { throw '工作台启动失败，请查看 outputs/logs/studio。' }
} catch { Write-Host $_.Exception.Message; Read-Host '按回车关闭' }
