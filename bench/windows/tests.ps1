# tests.ps1: the programs that build.ps1 has built, one after the other; the whole output of each goes into ./out
$n = [int] $env:NUMBER_OF_PROCESSORS
$bad = 0
New-Item -ItemType Directory -Force -Path out > $null
foreach ($t in (Get-Content tests.txt).Split(' ')) {
    $exe = "$PWD\build\bin\$t.exe"
    if (-not (Test-Path $exe)) { Write-Output "$t`: not built"; $bad = 1; continue }
    $a = @(); if ($t -eq 'test-backend-ops') { $a = 'test', '-b', 'CPU', '-j', "$n" }
    $s = Get-Date
    Push-Location src
    & $exe @a > "..\out\$t.txt" 2>&1
    $e = $LASTEXITCODE
    Pop-Location
    if ($e -ne 0) { $bad = 1 }
    $o = Get-Content "out\$t.txt"
    $wrong = @($o | Select-String -CaseSensitive -Pattern 'FAIL|ASSERT|error:')
    Write-Output "$t`: exit $e, $([int] ((Get-Date) - $s).TotalSeconds) s, $($wrong.Count) lines with a failure | $($o | Select-Object -Last 1)"
    if ($e -ne 0) { $wrong | Select-Object -First 40 | ForEach-Object { "    $($_.Line)" }; $o | Select-Object -Last 6 | ForEach-Object { "    $_" } }
}
exit $bad
