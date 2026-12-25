# queue.ps1 <tree> <build>: the tests of the CPU kernels in a build with MSVC's own compiler, native or for older processors
param([string] $tree, [string] $build)
$tests = 'test-fork-repack', 'test-fork-vec-dot', 'test-cpu-ops-exact', 'test-cpu-fusion', 'test-mul-mat-float', 'test-cpu-conv-step', 'test-cpu-delta-net-cells'
$tests = @($tests | Where-Object { Test-Path "src/tests/$_.cpp" })
$on = @{ native = ''; avxvnni = 'SSE42 AVX AVX2 FMA F16C BMI2 AVX_VNNI'; avx2 = 'SSE42 AVX AVX2 FMA F16C BMI2'; avx = 'SSE42 AVX'; sse42 = 'SSE42' }[$build]
$f = @("-DGGML_NATIVE=$(if ($build -eq 'native') { 'ON' } else { 'OFF' })")
if ($build -ne 'native') { foreach ($x in 'SSE42', 'AVX', 'AVX2', 'FMA', 'F16C', 'BMI2', 'AVX_VNNI') { $f += "-DGGML_$x=$(if ($on.Split(' ') -contains $x) { 'ON' } else { 'OFF' })" } }
$n = [int] $env:NUMBER_OF_PROCESSORS
Write-Output "$tree $(git -C src rev-parse --short=9 HEAD), $build, $((Get-CimInstance Win32_Processor).Name), $n hardware threads"
cmake -S src -B build -A x64 @f -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF > cfg.txt 2>&1
if ($LASTEXITCODE -ne 0) { Write-Output '!! configure fails'; Get-Content cfg.txt -Tail 30; exit 1 }
Select-String -Path cfg.txt -Pattern 'C compiler identification|Adding CPU backend' | ForEach-Object { $_.Line }
cmake --build build --config Release -j $n --target $tests > build.txt 2>&1
$bad = $LASTEXITCODE
Write-Output "cmake --build: exit $bad, warnings in ggml-cpu: $((Select-String -Path build.txt -Pattern 'ggml-cpu.*warning').Count)"
Select-String -Path build.txt -Pattern '\): (fatal )?error |: error (C|LNK|MSB)\d+' | ForEach-Object { ($_.Line -replace '\[[^\]]*\]$', '').Trim() } | Sort-Object -Unique | Select-Object -First 60
Select-String -Path build.txt -Pattern 'ggml-cpu.*warning' | ForEach-Object { ($_.Line -replace '\[[^\]]*\]$', '').Trim() } | Sort-Object -Unique | Select-Object -First 20
if ($build -eq 'avxvnni' -and (Get-CimInstance Win32_Processor).Name -notmatch '9V45|8573C|6973P') { Write-Output 'no AVX-VNNI here: built only'; exit $bad }
foreach ($t in $tests) {
    $exe = (Get-ChildItem -Path build -Recurse -Filter "$t.exe" | Select-Object -First 1).FullName
    if (-not $exe) { Write-Output "$t`: not built"; $bad = 1; continue }
    $s = Get-Date
    $o = & $exe 2>&1; $e = $LASTEXITCODE; if ($e -ne 0) { $bad = 1 }
    Write-Output "$t`: exit $e, $([int] ((Get-Date) - $s).TotalSeconds) s, $($o | Select-Object -Last 1)"
    if ($e -ne 0) { $o | Select-String -Pattern 'FAIL' | Select-Object -First 15 | ForEach-Object { $_.Line } }
}
exit $bad
