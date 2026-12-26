# tile5.ps1: one tile of the AVX2 kernel in several forms (tile5.s: what GCC and clang make of it for Linux and for Windows, and by hand): cycles a chunk
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "processor: $($cpu.Name.Trim()), $env:NUMBER_OF_PROCESSORS hardware threads"
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
clang++ -O2 -std=c++17 -mavx2 -mfma kit/bench/tile5.cpp kit/bench/tile5.s -o tile5.exe 2>&1 | Select-Object -First 10
if ($LASTEXITCODE -ne 0) { exit 1 }
foreach ($r in 1, 2) { & ./tile5.exe }
exit $LASTEXITCODE
