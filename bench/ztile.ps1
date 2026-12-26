# ztile.ps1: a full tile of the float driver as GCC 13.3 makes it for Zen 4 and Zen 3 (ztile.s), old and new: cycles a step
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "$($cpu.Name.Trim()), $env:NUMBER_OF_PROCESSORS hardware threads"
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
clang++ -O2 -std=c++17 -mxsave kit/bench/ztile.cpp kit/bench/ztile.s -o ztile.exe 2>&1 | Select-Object -First 10
if ($LASTEXITCODE -ne 0) { exit 1 }
foreach ($r in 1, 2) { & ./ztile.exe; if ($LASTEXITCODE -ne 0) { Write-Output "!! exit $LASTEXITCODE"; exit 1 } }
exit 0
