# avxvnni.ps1: the build that a processor with AVX-VNNI and without AVX-512 gets, made by hand on a machine that has more: with MSVC, without and with AVX-VNNI; tests and the time of single products
$n = [Math]::Min(4, [int] $env:NUMBER_OF_PROCESSORS)
$bad = 0
$p = (Get-CimInstance Win32_Processor).Name
Write-Output "processor: $p, $env:NUMBER_OF_PROCESSORS hardware threads"
if ($p -notmatch '9V45|8573C|6973P') { Write-Output 'no AVX-VNNI: nothing to do'; exit 0 }
$tests = 'test-fork-repack', 'test-fork-vec-dot'
foreach ($b in 'before', 'after') {
    Write-Output "== $b"
    $f = if ($b -eq 'after') { 'ON' } else { 'OFF' }
    cmake -S src -B $b -A x64 -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=OFF "-DGGML_AVX_VNNI=$f" -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF > "$b.cfg.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! configure fails"; Get-Content "$b.cfg.txt" -Tail 30; exit 1 }
    Select-String -Path "$b.cfg.txt" -Pattern 'C compiler identification|Adding CPU backend' | ForEach-Object { $_.Line }
    cmake --build $b --config Release -j $n --target $tests > "$b.build.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! build fails"; Select-String -Path "$b.build.txt" -Pattern 'error' | Select-Object -First 25 | ForEach-Object { $_.Line }; exit 1 }
    Write-Output "warnings of ggml-cpu: $((Select-String -Path "$b.build.txt" -Pattern 'ggml-cpu.*warning').Count)"
    foreach ($t in $tests) {
        $exe = (Get-ChildItem -Path $b -Recurse -Filter "$t.exe" | Select-Object -First 1).FullName
        $o = & $exe 2>&1; $e = $LASTEXITCODE; if ($e -ne 0) { $bad = 1 }
        Write-Output "$t`: exit $e, $($o | Select-Object -Last 1)"
    }
    cmake -S kit/bench -B "bench_$b" -A x64 "-DSRC=$PWD/src" "-DBUILD=$PWD/$b" > "bench_$b.txt" 2>&1
    cmake --build "bench_$b" --config Release >> "bench_$b.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! the timing does not build"; Get-Content "bench_$b.txt" -Tail 10; exit 1 }
    $o = & "./bench_$b/Release/upstream_repack.exe" 2>$null; $e = $LASTEXITCODE; if ($e -ne 0) { $bad = 1 }
    Write-Output "upstream_repack: exit $e, $($o | Select-Object -Last 1)"
}
foreach ($r in 1..4) {
    foreach ($b in 'before', 'after') {
        foreach ($t in 1, $n) { & "./bench_$b/Release/products.exe" $t 2>$null | ForEach-Object { "$b $r $_" } }
    }
}
# a native build with clang-cl reads FindSIMD.cmake too
Write-Output '== clang-cl, native: what CMake finds'
foreach ($b in 'before', 'after') {
    if ($b -eq 'after') { git -C src apply "$PWD/kit/bench/probes.patch" }
    cmake -S src -B "cl_$b" -A x64 -T ClangCL -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF > "cl_$b.txt" 2>&1
    Write-Output "$b`: exit $LASTEXITCODE"
    Select-String -Path "cl_$b.txt" -Pattern 'C compiler identification|Performing Test HAS_AVX.* - |Adding CPU backend' | ForEach-Object { $_.Line }
}
exit $bad
