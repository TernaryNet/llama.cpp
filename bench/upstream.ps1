# (test-backend-ops.cpp has __builtin_popcountll, which MSVC does not know: a stand-in)
# upstream.ps1: ./src built with MSVC as it is and with ./kit/bench/probes.patch; upstream's tests of the CPU kernels, whose VNNI code the probes switch on too
$n = [Math]::Min(4, [int] $env:NUMBER_OF_PROCESSORS)
$bad = 0
Write-Output "processor: $((Get-CimInstance Win32_Processor).Name), $env:NUMBER_OF_PROCESSORS hardware threads"
foreach ($b in 'before', 'after') {
    Write-Output "== $b"
    if ($b -eq 'after') { git -C src apply "$PWD/kit/bench/probes.patch"; if ($LASTEXITCODE -ne 0) { Write-Output '!! the patch does not apply'; exit 1 } }
    cmake -S src -B $b -A x64 -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF "-DCMAKE_CXX_FLAGS=/DWIN32 /D_WINDOWS /EHsc /GR /FIintrin.h /D__builtin_popcountll=__popcnt64" > "$b.cfg.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! configure fails"; Get-Content "$b.cfg.txt" -Tail 30; exit 1 }
    Select-String -Path "$b.cfg.txt" -Pattern 'C compiler identification|Adding CPU backend' | ForEach-Object { $_.Line }
    cmake --build $b --config Release -j $n --target test-quantize-fns test-backend-ops > "$b.build.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! build fails"; Select-String -Path "$b.build.txt" -Pattern 'error' | Select-Object -First 25 | ForEach-Object { $_.Line }; exit 1 }
    Write-Output "warnings of ggml-cpu: $((Select-String -Path "$b.build.txt" -Pattern 'ggml-cpu.*warning').Count)"
    cmake -S kit/bench -B "bench_$b" -A x64 "-DSRC=$PWD/src" "-DBUILD=$PWD/$b" > "bench_$b.txt" 2>&1
    cmake --build "bench_$b" --config Release >> "bench_$b.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! the check does not build"; Get-Content "bench_$b.txt" -Tail 10; exit 1 }
    $q = (Get-ChildItem -Path $b -Recurse -Filter 'test-quantize-fns.exe' | Select-Object -First 1).FullName
    $o = & $q -v 2>&1; $e = $LASTEXITCODE; if ($e -ne 0) { $bad = 1 }
    Write-Output "test-quantize-fns: exit $e, $($o | Select-Object -Last 1)"
    $q = (Get-ChildItem -Path $b -Recurse -Filter 'test-backend-ops.exe' | Select-Object -First 1).FullName
    $o = & $q test -b CPU -o 'MUL_MAT,MUL_MAT_ID' -p 'type_a=(q2_K|q4_0|q4_1|q4_K|q5_0|q5_K|q6_K|q8_0|iq4_nl|iq2_xxs|iq3_xxs|iq4_xs|iq1_s),' -j $n 2>&1; $e = $LASTEXITCODE; if ($e -ne 0) { $bad = 1; $o | Select-String -Pattern 'FAIL' | Select-Object -First 20 | ForEach-Object { $_.Line } }
    Write-Output "test-backend-ops -b CPU, products of upstream's types: exit $e, $(($o | Select-String -Pattern 'tests passed' | Select-Object -Last 1).Line)"
    $o = & "./bench_$b/Release/upstream_repack.exe" 2>$null; $e = $LASTEXITCODE; if ($e -ne 0) { $bad = 1 }
    $o | ForEach-Object { "upstream_repack: $_" }
    Write-Output "upstream_repack: exit $e"
}
exit $bad
