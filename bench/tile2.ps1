# tile2.ps1: one tile of the AVX2 kernel in several forms (tile2.s: what GCC and clang make of it on Linux, and by hand in several orders): cycles a chunk
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "processor: $($cpu.Name.Trim()), $env:NUMBER_OF_PROCESSORS hardware threads"
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
clang++ -O2 -std=c++17 -mavx2 -mfma kit/bench/tile2.cpp kit/bench/tile2.s -o tile2.exe 2>&1 | Select-Object -First 10
if ($LASTEXITCODE -ne 0) { exit 1 }
foreach ($r in 1, 2) { & ./tile2.exe }
exit $LASTEXITCODE
