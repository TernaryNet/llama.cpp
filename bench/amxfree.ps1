# amxfree.ps1: on a machine with AMX: test-thread-safety in the build of the job x64-openblas (without BLAS): ./src as it is ("before", which must have the old line) and with the AMX buffer's memory given back by ggml_aligned_free ("after"), three runs each
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$amx = @('' | & clang -march=native -dM -E -x c - | Select-String 'AMX').Count
Write-Output "$($cpu.Name.Trim()), $n hardware threads, $amx macros of AMX with -march=native"
if (-not $amx) { exit 0 }
$f = "$PWD/src/ggml/src/ggml-cpu/amx/amx.cpp"
$old = "`n    free(buffer->context);`n"; $new = "`n    ggml_aligned_free(buffer->context, buffer->size);`n"
$text = [IO.File]::ReadAllText($f).Replace("`r`n", "`n")
if ($text.Split($old).Count -ne 2) { Write-Output '!! the old line is not there once'; exit 1 }
cmake -S src -B build -G "Ninja Multi-Config" -D CMAKE_TOOLCHAIN_FILE=cmake/x64-windows-llvm.cmake -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_BORINGSSL=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF > cfg.txt 2>&1
if ($LASTEXITCODE -ne 0) { Get-Content cfg.txt -Tail 30; exit 1 }
$bad = 0
foreach ($b in 'before', 'after') {
    [IO.File]::WriteAllText($f, $(if ($b -eq 'after') { $text.Replace($old, $new) } else { $text }))
    Write-Output "== $b`: commit $(git -C src rev-parse --short=9 HEAD), amx.cpp $(git hash-object --no-filters $f)"
    cmake --build build --config Release -j $n --target test-thread-safety > "$b.build.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output '!! build fails'; Select-String -Path "$b.build.txt" -Pattern 'error' | Select-Object -First 15 | ForEach-Object { $_.Line }; exit 1 }
    foreach ($r in 1..3) {
        ctest --test-dir build -C Release -R 'test-thread-safety|test-download-model' --verbose --timeout 900 > "$b.$r.txt" 2>&1
        $e = $LASTEXITCODE
        if ($r -eq 1) { Select-String -Path "$b.$r.txt" -Pattern 'AMX_INT8 = \d' | Select-Object -First 1 | ForEach-Object { $_.Matches[0].Value }; Select-String -Path "$b.$r.txt" -Pattern 'load_backend: loaded CPU' | Select-Object -First 1 | ForEach-Object { ($_.Line -split 'from ')[-1] } }
        $l = (Select-String -Path "$b.$r.txt" -Pattern 'Test +#\d+: test-thread-safety' | Select-Object -Last 1).Line
        Write-Output "run $r`: ctest $e; $l"
        if ($b -eq 'after' -and $e -ne 0) { $bad = 1; Get-Content "$b.$r.txt" -Tail 20 }
    }
}
exit $bad
