# ftile.ps1 [processor, or msvc for Microsoft's compiler alone]: the float driver's tile as it is in ./src ("old") and with bench/ftile.patch ("new": a value that several products take is loaded once): two layers of T-Qwen4's vision encoder (vit.cpp), clang and the machine's MinGW GCC, for AVX2 and for this processor, milliseconds a layer in turns
param([string] $only = '', [int] $rounds = 4)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "$($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads"
$kinds = 'clang', 'gcc'
if ($only -eq 'msvc') { $kinds = , 'msvc' } elseif ($only -and $cpu.Name -notmatch $only) { exit 0 }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$gcc = 'C:\mingw64\bin'
$env:PATH = "C:\Program Files\LLVM\bin;$gcc;$env:PATH"
if (-not (Test-Path "$gcc\g++.exe")) { Write-Output '!! no GCC here'; exit 1 }
& "$gcc\g++.exe" --version | Select-Object -First 1
$off = '-DBUILD_SHARED_LIBS=OFF', '-DGGML_OPENMP=OFF', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_TESTS=OFF'
# GCC does not align the stack to 32 or 64 bytes on Windows: the assembler writes every aligned move as an unaligned one, which costs nothing where the address is aligned
$with = @{
    msvc  = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl'
    clang = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$PWD/src/cmake/x64-windows-llvm.cmake"
    gcc   = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_C_COMPILER=$gcc/gcc.exe", "-DCMAKE_CXX_COMPILER=$gcc/g++.exe", '-DCMAKE_C_FLAGS=-Wa,-muse-unaligned-vector-move', '-DCMAKE_CXX_FLAGS=-Wa,-muse-unaligned-vector-move', '-DCMAKE_EXE_LINKER_FLAGS=-static'
}
$for = @{
    avx2   = '-DGGML_NATIVE=OFF', '-DGGML_SSE42=ON', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_FMA=ON', '-DGGML_F16C=ON', '-DGGML_BMI2=ON'
    native = , '-DGGML_NATIVE=ON'
}
git -C src apply "$PWD/kit/bench/prof.patch"
if ($LASTEXITCODE -ne 0) { Write-Output '!! the clock does not fit'; exit 1 }
$c = "$PWD/src/ggml/src/ggml-cpu/ggml-cpu.c"
[IO.File]::WriteAllText($c, ([IO.File]::ReadAllText($c) -replace '(?s)static double fork_prof_now\(void\) \{.*?\n\}', "static double fork_prof_now(void) {`n    return 1e-6*ggml_time_us();`n}"))
$exe = [ordered] @{}
foreach ($w in $kinds) { foreach ($a in 'avx2', 'native') {
    $how = $with[$w]; $set = $for[$a]; $s = "${w}_$a"
    cmake -S src -B "b_$s" @how @off @set > cfg.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $s`: configure"; Get-Content cfg.txt -Tail 20; exit 1 }
    Select-String -Path cfg.txt -Pattern 'Adding CPU backend variant' | ForEach-Object { "$s`: $($_.Line)" }
    cmake -S kit/bench -B "v_$s" @how "-DSRC=$PWD/src" "-DBUILD=$PWD/b_$s" -DPROGRAMS=vit > v.txt 2>&1
    foreach ($t in 'old', 'new') {
        if ($t -eq 'new') { git -C src apply "$PWD/kit/bench/ftile.patch"; if ($LASTEXITCODE -ne 0) { Write-Output '!! the patch does not fit'; exit 1 } }
        cmake --build "b_$s" -j $n --target ggml > build.txt 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $s, $t`: build fails"; Select-String -Path build.txt -Pattern 'error' | Select-Object -First 8 | ForEach-Object { $_.Line }; exit 1 }
        # MinGW's linker looks for lib<name>.a
        if ($w -eq 'gcc') { Get-ChildItem -Path "b_$s/ggml/src" -Filter 'ggml*.a' | ForEach-Object { Copy-Item $_.FullName "$($_.DirectoryName)/lib$($_.Name)" -Force } }
        "$s, $t`: $((Select-String -Path build.txt -Pattern '^\[\d+/\d+\]').Count) steps"
        Get-ChildItem -Path "v_$s" -Recurse -Filter 'vit.exe' | Remove-Item
        cmake --build "v_$s" >> v.txt 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $s, $t`: the test does not build"; Get-Content v.txt -Tail 20; exit 1 }
        Copy-Item (Get-ChildItem -Path "v_$s" -Recurse -Filter 'vit.exe' | Select-Object -First 1).FullName "vit_${s}_$t.exe"
        $exe["${s}_$t"] = "$PWD/vit_${s}_$t.exe"
    }
    git -C src apply -R "$PWD/kit/bench/ftile.patch"
} }
$names = @($exe.Keys)
foreach ($r in 1..$rounds) { foreach ($i in 0..($names.Count - 1)) { $t = $names[$(if ($r % 2) { $i } else { $names.Count - 1 - $i })]; foreach ($k in 1, ([int] ($n/2)), $n) { $o = & $exe[$t] $k 1024 2 2 2>$null; if ($LASTEXITCODE -ne 0) { "!! $t ends with $LASTEXITCODE" }; "$t $r $o" } } }
$env:GGML_FORK_PROF = '1'
foreach ($t in $names) { Write-Output "-- $t, 1 thread"; & $exe[$t] 1 1024 2 1 2>&1 | Select-String 'FORK_PROF op' | Select-Object -First 6 | ForEach-Object { $_.Line } }
exit 0
