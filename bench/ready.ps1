# ready.ps1 <build>: ./src (a branch with its ready pull requests merged) with MSVC's own compiler: the server and the tests, native or for a kind of processor; clang-<build>: with the clang of the releases
param([string] $build, [string] $only = '')
$clang = $build -like 'clang-*'; $build = $build -replace '^clang-', ''
$tests = 'test-fork-repack', 'test-fork-vec-dot', 'test-inkling-fuse', 'test-inkling-cpu-ops', 'test-cpu-ops-exact', 'test-cpu-fusion', 'test-mul-mat-float', 'test-cpu-conv-step', 'test-cpu-delta-net-cells', 'test-llama-archs', 'test-arg-parser', 'test-barrier', 'test-backend-ops'
if ($only) { $tests = $only.Split(' ') }
$tests = @($tests | Where-Object { Test-Path "src/tests/$_.cpp" })
$on = @{ native = ''; noomp = ''; avx512 = 'SSE42 AVX AVX2 FMA F16C BMI2 AVX512 AVX512_VBMI AVX512_VNNI'; avxvnni = 'SSE42 AVX AVX2 FMA F16C BMI2 AVX_VNNI'; avx2 = 'SSE42 AVX AVX2 FMA F16C BMI2'; avx = 'SSE42 AVX'; sse42 = 'SSE42' }[$build]
$own = $build -in 'native', 'noomp'
$f = @("-DGGML_NATIVE=$(if ($own) { 'ON' } else { 'OFF' })", "-DGGML_OPENMP=$(if ($build -eq 'noomp') { 'OFF' } else { 'ON' })")
if (-not $own) { foreach ($x in 'SSE42', 'AVX', 'AVX2', 'FMA', 'F16C', 'BMI2', 'AVX512', 'AVX512_VBMI', 'AVX512_VNNI', 'AVX_VNNI') { $f += "-DGGML_$x=$(if ($on.Split(' ') -contains $x) { 'ON' } else { 'OFF' })" } }
$n = [int] $env:NUMBER_OF_PROCESSORS
$p = (Get-CimInstance Win32_Processor).Name.Trim()
Write-Output "$(git -C src log -1 --format='%h %s'), $build, $p, $n hardware threads"
$g = @('-A', 'x64')
if ($clang) {
    $vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
    cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
    $g = @('-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$PWD/src/cmake/x64-windows-llvm.cmake", '-DGGML_OPENMP_FETCH=ON')
}
foreach ($try in 1..4) {
    cmake -S src -B build @g @f -DLLAMA_BUILD_EXAMPLES=OFF > cfg.txt 2>&1
    # the OpenMP library is downloaded here, and the server does not always answer
    if ($LASTEXITCODE -eq 0 -or $try -eq 4 -or -not (Select-String -Path cfg.txt -Pattern 'HTTP response code' -Quiet)) { break }
    Write-Output "a download failed (try $try)"; Remove-Item -Recurse -Force build; Start-Sleep 60
}
if ($LASTEXITCODE -ne 0) { Write-Output '!! configure fails'; Get-Content cfg.txt -Tail 30; exit 1 }
Select-String -Path cfg.txt -Pattern 'C compiler identification|Adding CPU backend' | ForEach-Object { $_.Line }
cmake --build build --config Release -j $n --target (@('llama-server') + $tests) > build.txt 2>&1
$bad = $LASTEXITCODE
Write-Output "cmake --build: exit $bad"
Select-String -Path build.txt -Pattern '\): (fatal )?error |: (fatal )?error (C|LNK|MSB)\d+|: (fatal )?error: ' | ForEach-Object { ($_.Line -replace '\[[^\]]*\]$', '').Trim() } | Sort-Object -Unique | Select-Object -First 60
$server = (Get-ChildItem -Path build -Recurse -Filter 'llama-server.exe' | Select-Object -First 1).FullName
if ($server) { Write-Output "llama-server --version: $((& $server --version 2>&1 | Select-Object -First 2) -join ' | '), exit $LASTEXITCODE" } else { Write-Output 'llama-server: not built'; $bad = 1 }
if ($build -eq 'avx512' -and $p -notmatch '9V74|9V45|8573C|8370C|6973P') { Write-Output 'no AVX-512 here: built only'; exit $bad }
if ($build -eq 'avxvnni' -and $p -notmatch '9V45|8573C|6973P') { Write-Output 'no AVX-VNNI here: built only'; exit $bad }
foreach ($t in $tests) {
    $exe = (Get-ChildItem -Path build -Recurse -Filter "$t.exe" | Select-Object -First 1).FullName
    if (-not $exe) { Write-Output "$t`: not built"; $bad = 1; continue }
    $a = @(); if ($t -eq 'test-backend-ops') { $a = 'test', '-b', 'CPU', '-j', "$n" }
    $s = Get-Date
    # these two read files of the tree by their names in it
    Push-Location $(if ($t -in 'test-chat', 'test-chat-auto-parser') { 'src' } else { '.' })
    $o = & $exe @a 2>&1; $e = $LASTEXITCODE; Pop-Location; if ($e -ne 0) { $bad = 1 }
    Write-Output "$t`: exit $e, $([int] ((Get-Date) - $s).TotalSeconds) s, $($o | Select-Object -Last 1)"
    if ($e -ne 0) { $o | Select-String -Pattern 'FAIL|ASSERT|error' | Select-Object -First 15 | ForEach-Object { $_.Line }; $o | Select-Object -Last 4 }
}
exit $bad
