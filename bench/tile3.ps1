# tile3.ps1: the AVX2 kernels of one column and of one product a sum as clang makes them for Linux, with all pins and with pins_sums, on this processor
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "processor: $($cpu.Name.Trim()), $env:NUMBER_OF_PROCESSORS hardware threads"
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
clang++ -O2 -std=c++17 -mavx2 -mfma -D_CRT_SECURE_NO_WARNINGS kit/bench/tile3.cpp kit/bench/tile3.s -o tile3.exe 2>&1 | Select-Object -First 10
if ($LASTEXITCODE -ne 0) { exit 1 }
foreach ($r in 1, 2) { & ./tile3.exe }
exit $LASTEXITCODE
