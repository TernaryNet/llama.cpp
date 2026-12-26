# tile2.ps1: one tile of the AVX2 kernel in several forms (tile2.s: what GCC and clang make of it on Linux, and by hand in several orders): cycles a chunk
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "processor: $($cpu.Name.Trim()), $env:NUMBER_OF_PROCESSORS hardware threads"
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
clang++ -O2 -std=c++17 -mavx2 -mfma kit/bench/tile2.cpp kit/bench/tile2.s -o tile2.exe 2>&1 | Select-Object -First 10
if ($LASTEXITCODE -ne 0) { exit 1 }
foreach ($r in 1, 2) { & ./tile2.exe }
$e = $LASTEXITCODE
# what this clang makes of the file itself: asm/
New-Item -ItemType Directory -Force asm > $null
clang++ -O3 -std=c++17 -DNDEBUG '-msse4.2' -mf16c -mfma -mbmi2 -mavx -mavx2 -DGGML_USE_CPU_REPACK -Isrc/ggml/src -Isrc/ggml/src/ggml-cpu -Isrc/ggml/include -S src/ggml/src/ggml-cpu/repack-fork.cpp -o asm/clang_avx2.s 2>&1 | Select-Object -First 5
exit $e
