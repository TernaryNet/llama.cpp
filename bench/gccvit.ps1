# gccvit.ps1 [processor]: two layers of T-Qwen4's vision encoder (vit.cpp) with ./base and ./next, each built by clang and by the machine's MinGW GCC, for this processor: milliseconds a layer in turns, and where the time goes
param([string] $only = '', [int] $rounds = 4)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "$($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads"
if ($only -and $cpu.Name -notmatch $only) { exit 0 }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$gcc = 'C:\mingw64\bin'
$env:PATH = "C:\Program Files\LLVM\bin;$gcc;$env:PATH"
if (-not (Test-Path "$gcc\g++.exe")) { Write-Output '!! no GCC here'; exit 1 }
& "$gcc\g++.exe" --version | Select-Object -First 1
& "$gcc\as.exe" --version | Select-Object -First 1
$off = '-DBUILD_SHARED_LIBS=OFF', '-DGGML_OPENMP=OFF', '-DGGML_NATIVE=ON', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_TESTS=OFF'
# GCC does not align the stack to 32 or 64 bytes on Windows: the assembler writes every aligned move as an unaligned one, which costs nothing where the address is aligned
$with = @{
    clang = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$PWD/next/cmake/x64-windows-llvm.cmake"
    gcc   = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_C_COMPILER=$gcc/gcc.exe", "-DCMAKE_CXX_COMPILER=$gcc/g++.exe", '-DCMAKE_C_FLAGS=-Wa,-muse-unaligned-vector-move', '-DCMAKE_CXX_FLAGS=-Wa,-muse-unaligned-vector-move', '-DCMAKE_EXE_LINKER_FLAGS=-static'
}
$exe = [ordered] @{}
foreach ($t in 'base', 'next') {
    git -C $t apply "$PWD/kit/bench/prof.patch"
    if ($LASTEXITCODE -ne 0) { Write-Output "!! the clock does not fit $t"; exit 1 }
    $c = "$PWD/$t/ggml/src/ggml-cpu/ggml-cpu.c"
    [IO.File]::WriteAllText($c, ([IO.File]::ReadAllText($c) -replace '(?s)static double fork_prof_now\(void\) \{.*?\n\}', "static double fork_prof_now(void) {`n    return 1e-6*ggml_time_us();`n}"))
    foreach ($w in 'clang', 'gcc') {
        $how = $with[$w]
        cmake -S $t -B "b_${t}_$w" @how @off > cfg.txt 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $t, $w`: configure"; Get-Content cfg.txt -Tail 20; exit 1 }
        Select-String -Path cfg.txt -Pattern 'Adding CPU backend variant' | ForEach-Object { "$t $w`: $($_.Line)" }
        cmake --build "b_${t}_$w" -j $n --target ggml > build.txt 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $t, $w`: build fails"; Select-String -Path build.txt -Pattern 'error' | Select-Object -First 8 | ForEach-Object { $_.Line }; exit 1 }
        # MinGW's linker looks for lib<name>.a
        if ($w -eq 'gcc') { Get-ChildItem -Path "b_${t}_$w/ggml/src" -Filter 'ggml*.a' | ForEach-Object { Copy-Item $_.FullName "$($_.DirectoryName)/lib$($_.Name)" -Force } }
        cmake -S kit/bench -B "v_${t}_$w" @how "-DSRC=$PWD/$t" "-DBUILD=$PWD/b_${t}_$w" -DPROGRAMS=vit > v.txt 2>&1
        cmake --build "v_${t}_$w" >> v.txt 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $t, $w`: the test does not build"; Get-Content v.txt -Tail 20; exit 1 }
        $exe["${t}_$w"] = (Get-ChildItem -Path "v_${t}_$w" -Recurse -Filter 'vit.exe' | Select-Object -First 1).FullName
    }
}
$names = @($exe.Keys)
foreach ($r in 1..$rounds) { foreach ($i in 0..3) { $t = $names[($i + $r) % 4]; foreach ($k in 1, ([int] ($n/2)), $n) { $o = & $exe[$t] $k 1024 2 3 2>$null; if ($LASTEXITCODE -ne 0) { "!! $t ends with $LASTEXITCODE" }; "$t $r $o" } } }
$env:GGML_FORK_PROF = '1'
foreach ($t in $names) { Write-Output "-- $t, 1 thread"; & $exe[$t] 1 1024 2 1 2>&1 | Select-String 'FORK_PROF op' | Select-Object -First 9 | ForEach-Object { $_.Line } }
exit 0
