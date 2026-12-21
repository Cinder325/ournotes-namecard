function Get-NamecardPython {
    $namecardRoot = Split-Path -Parent $PSScriptRoot
    $namecardVenv = Join-Path $namecardRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $namecardVenv) { return $namecardVenv }
    $namecardRuntime = Join-Path $namecardRoot 'profiles\desktop.local.json'
    if (-not (Test-Path -LiteralPath $namecardRuntime)) {
        $namecardRuntime = Join-Path $namecardRoot 'profiles\runtime.local.json'
    }
    if (Test-Path -LiteralPath $namecardRuntime) {
        $namecardValue = Get-Content -LiteralPath $namecardRuntime -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($namecardValue.python -and (Test-Path -LiteralPath $namecardValue.python)) { return $namecardValue.python }
        throw '本地 Python 路径不存在，请检查 profiles/runtime.local.json。'
    }
    return (Get-Command python -ErrorAction Stop).Source
}
