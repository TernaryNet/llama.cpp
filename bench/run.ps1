# run.ps1 <tree>: ./src built with MSVC as it is and with ./kit/bench/msvc.patch; what CMake finds, the tests, and the time of single products
param([string] $tree)
$tests = @{
    'qwen4'                 = @('test-fork-repack', 'test-fork-vec-dot', 'test-cpu-ops-exact')
    'cpu-fuse-expert-block' = @('test-fork-repack', 'test-cpu-fusion', 'test-cpu-ops-exact')
    'cpu-plain-rows'        = @('test-fork-repack')
    'inkling-own-ops'       = @('test-fork-repack', 'test-fork-vec-dot', 'test-inkling-cpu-ops')
}[$tree]
$bad = 0
$n = [Math]::Min(4, [int] $env:NUMBER_OF_PROCESSORS)
Write-Output "processor: $((Get-CimInstance Win32_Processor).Name), $env:NUMBER_OF_PROCESSORS hardware threads"
Write-Output "$tree $(git -C src rev-parse --short=9 HEAD)"
foreach ($b in 'before', 'after') {
    Write-Output "== $b"
    if ($b -eq 'after') { git -C src apply "$PWD/kit/bench/msvc.patch"; if ($LASTEXITCODE -ne 0) { Write-Output '!! the patch does not apply'; exit 1 } }
    cmake -S src -B $b -A x64 -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF > "$b.cfg.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! configure fails"; Get-Content "$b.cfg.txt" -Tail 30; exit 1 }
    Select-String -Path "$b.cfg.txt" -Pattern 'compiler identification|Performing Test HAS_AVX.* - |Performing Test HAS_FMA.* - |Adding CPU backend' | ForEach-Object { $_.Line }
    cmake --build $b --config Release -j $n --target $tests > "$b.build.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! build fails"; Select-String -Path "$b.build.txt" -Pattern 'error' | Select-Object -First 25 | ForEach-Object { $_.Line }; $bad = 1; continue }
    Write-Output "warnings in the fork's kernels: $((Select-String -Path "$b.build.txt" -Pattern 'repack-fork.*warning|ops\.cpp.*warning').Count)"
    foreach ($t in $tests) {
        $exe = (Get-ChildItem -Path $b -Recurse -Filter "$t.exe" | Select-Object -First 1).FullName
        $o = & $exe 2>&1
        $e = $LASTEXITCODE
        Write-Output "$t`: exit $e, $($o | Select-Object -Last 1)"
        if ($e -ne 0) { $bad = 1; $o | Select-Object -Last 15 }
    }
    cmake -S kit/bench -B "bench_$b" -A x64 "-DSRC=$PWD/src" "-DBUILD=$PWD/$b" > "bench_$b.txt" 2>&1
    cmake --build "bench_$b" --config Release >> "bench_$b.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! the timing does not build"; Get-Content "bench_$b.txt" -Tail 10; continue }
    foreach ($t in 1, $n) { & "./bench_$b/Release/products.exe" $t 2>$null }
}
exit $bad
