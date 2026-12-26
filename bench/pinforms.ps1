# pinforms.ps1 [processor]: clang's AVX2 build as a release has it, as it is and with each bench/pin_*.patch: the time of single operations, in turns
param([string] $only = '', [int] $rounds = 3)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "processor: $($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads"
if ($only -and $cpu.Name -notmatch $only) { exit 0 }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
$clang = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$PWD/src/cmake/x64-windows-llvm.cmake"
$avx2 = '-DGGML_NATIVE=OFF', '-DGGML_SSE42=ON', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_FMA=ON', '-DGGML_F16C=ON', '-DGGML_BMI2=ON'
$off = '-DBUILD_SHARED_LIBS=OFF', '-DGGML_OPENMP=OFF', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_TESTS=OFF'
$kinds = [ordered] @{ avx2 = $avx2; native = @('-DGGML_NATIVE=ON') }
foreach ($k in $kinds.Keys) {
    $a = $kinds[$k]
    cmake -S src -B "lib_$k" @clang @a @off > cfg.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Get-Content cfg.txt -Tail 20; exit 1 }
}
$exe = [ordered] @{}
foreach ($f in @('base') + @(Get-ChildItem kit/bench/pin_*.patch | ForEach-Object { $_.BaseName -replace '^pin_', '' })) {
    git -C src checkout -q -- .
    if ($f -ne 'base') { git -C src apply "$PWD/kit/bench/pin_$f.patch"; if ($LASTEXITCODE -ne 0) { Write-Output "!! pin_$f.patch does not fit"; exit 1 } }
    foreach ($k in $kinds.Keys) {
        cmake --build "lib_$k" -j $n --target ggml > "build_$f.txt" 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $f`: build fails"; Select-String -Path "build_$f.txt" -Pattern 'error' | Select-Object -First 8 | ForEach-Object { $_.Line }; exit 1 }
        cmake -S kit/bench -B "bench_${k}_$f" @clang "-DSRC=$PWD/src" "-DBUILD=$PWD/lib_$k" -DPROGRAMS=kernels > "bench_$f.txt" 2>&1
        cmake --build "bench_${k}_$f" >> "bench_$f.txt" 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $f`: the timing does not build"; Get-Content "bench_$f.txt" -Tail 10; exit 1 }
        $exe["$f $k"] = (Get-ChildItem -Path "bench_${k}_$f" -Recurse -Filter 'kernels.exe' | Select-Object -First 1).FullName
    }
}
foreach ($r in 1..$rounds) {
    $list = @($exe.Keys); if ($r % 2 -eq 0) { [array]::Reverse($list) }
    foreach ($f in $list) { foreach ($t in 1, $n) { & $exe[$f] $t 0.3 2>$null | ForEach-Object { "form $f $r $_" } } }
}
exit 0
