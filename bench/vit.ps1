# vit.ps1 [processor]: two layers of T-Qwen4's vision encoder (vit.cpp) with ./base and ./next, clang, for this processor: milliseconds a layer in turns, and where the time goes
param([string] $only = '', [int] $rounds = 4)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "$($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads"
if ($only -and $cpu.Name -notmatch $only) { exit 0 }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
$off = '-DBUILD_SHARED_LIBS=OFF', '-DGGML_OPENMP=OFF', '-DGGML_NATIVE=ON', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_TESTS=OFF'
$exe = [ordered] @{}
foreach ($t in 'base', 'next') {
    git -C $t apply "$PWD/kit/bench/prof.patch"
    if ($LASTEXITCODE -ne 0) { Write-Output "!! the clock does not fit $t"; exit 1 }
    $c = "$PWD/$t/ggml/src/ggml-cpu/ggml-cpu.c"
    [IO.File]::WriteAllText($c, ([IO.File]::ReadAllText($c) -replace '(?s)static double fork_prof_now\(void\) \{.*?\n\}', "static double fork_prof_now(void) {`n    return 1e-6*ggml_time_us();`n}"))
    $clang = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$PWD/next/cmake/x64-windows-llvm.cmake"
    cmake -S $t -B "b_$t" @clang @off > cfg.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Get-Content cfg.txt -Tail 20; exit 1 }
    cmake --build "b_$t" -j $n --target ggml > build.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: build fails"; Select-String -Path build.txt -Pattern 'error' | Select-Object -First 8 | ForEach-Object { $_.Line }; exit 1 }
    cmake -S kit/bench -B "v_$t" @clang "-DSRC=$PWD/$t" "-DBUILD=$PWD/b_$t" -DPROGRAMS=vit > v.txt 2>&1
    cmake --build "v_$t" >> v.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: the test does not build"; Get-Content v.txt -Tail 20; exit 1 }
    $exe[$t] = (Get-ChildItem -Path "v_$t" -Recurse -Filter 'vit.exe' | Select-Object -First 1).FullName
}
foreach ($r in 1..$rounds) { foreach ($t in $(if ($r % 2) { 'base', 'next' } else { 'next', 'base' })) { foreach ($k in 1, ([int] ($n/2)), $n) { "$t $r $(& $exe[$t] $k 1024 2 3 2>$null)" } } }
$env:GGML_FORK_PROF = '1'
foreach ($t in 'base', 'next') { foreach ($k in 1, ([int] ($n/2))) { Write-Output "-- $t, $k threads"; & $exe[$t] $k 1024 2 1 2>&1 | Select-String 'FORK_PROF op' | Select-Object -First 9 | ForEach-Object { $_.Line } } }
exit 0
