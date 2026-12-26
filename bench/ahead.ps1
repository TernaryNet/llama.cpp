# ahead.ps1 [processor]: Microsoft's compiler makes one request of a loop of fixed length that only prefetches: the read-ahead of the repacked kernels as it is (cl_own), without a loop (cl_fold), with a barrier in the loop (cl_barrier), and clang: one column, weights in the cache and from memory, microseconds in turns
param([string] $only = '6973P|8573C|8370C', [int] $rounds = 3)
if (-not $only) { $only = '6973P|8573C|8370C' }
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "$($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads"
if ($cpu.Name -notmatch $only) { exit 0 }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
$off = '-DGGML_NATIVE=ON', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_TESTS=OFF'
$cl = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl'
$clang = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$PWD/src/cmake/x64-windows-llvm.cmake"
$builds = [ordered] @{ cl_own = $cl + '-DGGML_OPENMP=OFF'; cl_fold = $cl + '-DGGML_OPENMP=OFF'; cl_barrier = $cl + '-DGGML_OPENMP=OFF'; clang_own = $clang + '-DGGML_OPENMP=OFF' }
$exe = [ordered] @{}
foreach ($b in $builds.Keys) {
    $a = $builds[$b]; $kit = if ($b -like 'clang*') { $clang } else { $cl }
    git -C src checkout -q -- ggml/src/ggml-cpu/repack-fork.cpp
    $p = "$PWD/kit/bench/ahead_$($b -replace '^.*_', '').patch"
    if (Test-Path $p) { git -C src apply $p; if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: the patch does not fit"; continue } }
    foreach ($try in 1..3) { cmake -S src -B "b_$b" @a @off > cfg.txt 2>&1; if ($LASTEXITCODE -eq 0) { break }; Start-Sleep 20 }
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: configure"; Get-Content cfg.txt -Tail 12; continue }
    Select-String -Path cfg.txt -Pattern 'Adding CPU backend variant' | ForEach-Object { "$b`: $($_.Line)" }
    cmake --build "b_$b" -j $n --target ggml > build.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: build fails"; Select-String -Path build.txt -Pattern 'error' | Select-Object -First 6 | ForEach-Object { $_.Line }; continue }
    $obj = (Get-ChildItem -Path "b_$b" -Recurse -Filter 'repack-fork.cpp.obj' | Select-Object -First 1).FullName
    $d = @(dumpbin /nologo /disasm:nobytes $obj | Select-String 'prefetcht[01]')
    Write-Output "$b`: $($d.Count) requests in the object code"
    cmake -S kit/bench -B "v_$b" @kit "-DSRC=$PWD/src" "-DBUILD=$PWD/b_$b" -DPROGRAMS=onecol > v.txt 2>&1
    cmake --build "v_$b" >> v.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: the test does not build"; Get-Content v.txt -Tail 12; continue }
    # the programs find the libraries beside them
    $d = (Get-ChildItem -Path "v_$b" -Recurse -Filter 'onecol.exe' | Select-Object -First 1).DirectoryName
    Get-ChildItem -Path "b_$b" -Recurse -Filter '*.dll' | ForEach-Object { Copy-Item $_.FullName $d -Force }
    $exe[$b] = "$d\onecol.exe"
}
$cases = 'd:t3_2:2048:512:1', 'd:t3_2:2048:65536:1', 'd:u27_1:2048:256:1', 'd:u27_1:2048:49152:1', 'a:t3_2:512:2048:160:8:1', 'b:t3_2:2048:512:160:8:1', 'd:u27_1:2048:256:512'
foreach ($r in 1..$rounds) { foreach ($k in 1, 2) { foreach ($b in $(if ($r % 2) { @($exe.Keys) } else { @($exe.Keys)[($exe.Count - 1)..0] })) { & $exe[$b] $b $k 250 @cases 2>&1 | Select-String 'RESULT' | ForEach-Object { $_.Line }; if ($LASTEXITCODE -ne 0) { "!! $b ends with $LASTEXITCODE" } } } }
exit 0
