# atomics.ps1: ./src built with MSVC as it is and with ./kit/bench/own.patch, both with its OpenMP and without: the time of small nodes, in turns
$n = [int] $env:NUMBER_OF_PROCESSORS
Write-Output "processor: $((Get-CimInstance Win32_Processor).Name), $n hardware threads"
$names = @()
foreach ($p in 'before', 'after') {
    if ($p -eq 'after') { git -C src apply "$PWD/kit/bench/own.patch"; if ($LASTEXITCODE -ne 0) { Write-Output '!! the patch does not apply'; exit 1 } }
    foreach ($o in 'ON', 'OFF') {
        $b = "$p`_openmp_$o"; $names += $b
        cmake -S src -B $b -A x64 -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF "-DGGML_OPENMP=$o" -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=OFF > "$b.cfg.txt" 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! configure fails"; Get-Content "$b.cfg.txt" -Tail 30; exit 1 }
        cmake --build $b --config Release -j $n --target ggml > "$b.build.txt" 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! build fails"; Select-String -Path "$b.build.txt" -Pattern 'error' | Select-Object -First 25 | ForEach-Object { $_.Line }; exit 1 }
        $w = @(Select-String -Path "$b.build.txt" -Pattern 'ggml-cpu.c.*warning')
        Write-Output ($b + ': warnings in ggml-cpu.c: ' + $w.Count)
        cmake -S kit/bench -B "bench_$b" -A x64 "-DSRC=$PWD/src" "-DBUILD=$PWD/$b" -DPROGRAMS=nodes > "bench_$b.txt" 2>&1
        cmake --build "bench_$b" --config Release >> "bench_$b.txt" 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! the timing does not build"; Get-Content "bench_$b.txt" -Tail 10; exit 1 }
    }
}
$bad = 0
foreach ($r in 1..6) {
    foreach ($b in $names) {
        foreach ($t in 2, $n) { $o = & "./bench_$b/Release/nodes.exe" $t 2>$null; "$b $r $o"; if ($LASTEXITCODE -ne 0 -or "$o" -notmatch ', 0 of') { $bad = 1 } }
    }
}
exit $bad
