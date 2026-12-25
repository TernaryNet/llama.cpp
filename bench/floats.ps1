# floats.ps1: ./src with bench/floats.patch: products with float weights with other sizes of a job of the float driver (floats.cpp), which has to fit into the second-level cache: 512 KB on Zen 3, 1 MB on Zen 4 and 5, 2 MB on the Xeons
param([string] $only = '')
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
if ($only -and $cpu.Name -notmatch $only) { Write-Output "another processor: $($cpu.Name)"; exit 0 }
Write-Output "processor: $($cpu.Name), $n hardware threads, second-level cache $($cpu.L2CacheSize) KB on $($cpu.NumberOfCores) cores"
git -C src apply "$PWD/kit/bench/floats.patch"
if ($LASTEXITCODE -ne 0) { Write-Output '!! the patch does not apply'; exit 1 }
foreach ($b in 'native', 'avx2') {
    $f = @('-DGGML_NATIVE=ON')
    if ($b -eq 'avx2') { $f = @('-DGGML_NATIVE=OFF', '-DGGML_SSE42=ON', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_FMA=ON', '-DGGML_F16C=ON', '-DGGML_BMI2=ON') }
    cmake -S src -B $b -A x64 @f -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=OFF > "$b.cfg.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! configure fails"; Get-Content "$b.cfg.txt" -Tail 30; exit 1 }
    cmake --build $b --config Release -j $n --target ggml > "$b.build.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! build fails"; Select-String -Path "$b.build.txt" -Pattern 'error' | Select-Object -First 25 | ForEach-Object { $_.Line }; exit 1 }
    cmake -S kit/bench -B "bench_$b" -A x64 "-DSRC=$PWD/src" "-DBUILD=$PWD/$b" -DPROGRAMS=floats > "bench_$b.txt" 2>&1
    cmake --build "bench_$b" --config Release >> "bench_$b.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! the timing does not build"; Get-Content "bench_$b.txt" -Tail 10; exit 1 }
}
foreach ($b in 'native', 'avx2') { foreach ($t in ([int] ($n/2)), $n) { & "./bench_$b/Release/floats.exe" $t 9 2>$null | ForEach-Object { "$b $_" } } }
exit 0
