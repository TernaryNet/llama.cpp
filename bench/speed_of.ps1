# speed_of.ps1 <types>: ./src built with MSVC as it is and with ./kit/bench/probes.patch; the time of single products with these types of weights, both in turns
param([string] $types)
$n = [Math]::Min(4, [int] $env:NUMBER_OF_PROCESSORS)
Write-Output "processor: $((Get-CimInstance Win32_Processor).Name), $env:NUMBER_OF_PROCESSORS hardware threads"
foreach ($b in 'before', 'after') {
    if ($b -eq 'after') { git -C src apply "$PWD/kit/bench/probes.patch"; if ($LASTEXITCODE -ne 0) { Write-Output '!! the patch does not apply'; exit 1 } }
    cmake -S src -B $b -A x64 -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF > "$b.cfg.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! configure fails"; Get-Content "$b.cfg.txt" -Tail 30; exit 1 }
    Select-String -Path "$b.cfg.txt" -Pattern 'C compiler identification|Adding CPU backend' | ForEach-Object { "$b`: " + $_.Line }
    cmake --build $b --config Release -j $n --target ggml > "$b.build.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! build fails"; Select-String -Path "$b.build.txt" -Pattern 'error' | Select-Object -First 25 | ForEach-Object { $_.Line }; exit 1 }
    cmake -S kit/bench -B "bench_$b" -A x64 "-DSRC=$PWD/src" "-DBUILD=$PWD/$b" -DPROGRAMS=products "-DTYPES=$types" > "bench_$b.txt" 2>&1
    cmake --build "bench_$b" --config Release >> "bench_$b.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! the timing does not build"; Get-Content "bench_$b.txt" -Tail 10; exit 1 }
}
foreach ($r in 1..4) {
    foreach ($b in 'before', 'after') {
        foreach ($t in 1, $n) { & "./bench_$b/Release/products.exe" $t 2>$null | ForEach-Object { "$b $r $_" } }
    }
}
exit 0
