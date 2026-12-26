# compilers.ps1: ./src built with Visual Studio's own compiler and with clang, for this processor and for AVX2: the time of single operations (kernels.cpp), in turns.
# Without OpenMP, so that both have the same threads. each_*: Visual Studio's with bench/each.patch (./each), pins_*: clang's with bench/pins.patch (./pins). asm/: the listings of the kernels with Visual Studio's
param([string] $only = '', [int] $rounds = 3)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "processor: $($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads"
Write-Output "src $(git -C src log -1 --format='%h %s')"
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
$avx2 = '-DGGML_NATIVE=OFF', '-DGGML_SSE42=ON', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_FMA=ON', '-DGGML_F16C=ON', '-DGGML_BMI2=ON'
$off = '-DBUILD_SHARED_LIBS=OFF', '-DGGML_OPENMP=OFF', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_TESTS=OFF'
$clang = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$PWD/src/cmake/x64-windows-llvm.cmake"
# the developer's command prompt, which docs/build.md asks for
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
foreach ($x in 'each', 'pins') {
    git -C src worktree add -q "$PWD/$x" HEAD
    git -C $x apply "$PWD/kit/bench/$x.patch"
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $x.patch does not fit"; exit 1 }
}
New-Item -ItemType Directory -Force asm > $null
$kinds = [ordered] @{
    avx512  = '/arch:AVX512', '/D__AVX512VBMI__', '/D__AVX512VNNI__', '/D__AVXVNNI__'
    avxvnni = '/arch:AVX2', '/D__AVXVNNI__'
    avx2    = '/arch:AVX2'
}
$ok = @{ src = $true; each = $true; pins = $true }
foreach ($t in 'src', 'each') { foreach ($k in $kinds.Keys) { foreach ($f in 'repack-fork', 'ops') {
    $s = Get-Date
    $o = & cl /nologo /c /O2 /Ob2 /DNDEBUG /std:c++17 /EHsc /MD /DGGML_USE_CPU_REPACK /DGGML_SCHED_MAX_COPIES=4 /D_CRT_SECURE_NO_WARNINGS @($kinds[$k]) "-I$t/ggml/src" "-I$t/ggml/src/ggml-cpu" "-I$t/ggml/include" /FAs "/Faasm/$f.$t.$k.asm" "/Foasm/x.obj" "$t/ggml/src/ggml-cpu/$f.cpp" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! listing $f $t $k`:"; $o | Select-Object -First 12 | ForEach-Object { "$_" }; $ok[$t] = $false } else { Write-Output "listing $f $t $k`: $([int] ((Get-Item "asm/$f.$t.$k.asm").Length/1KB)) KB, $([int] ((Get-Date) - $s).TotalSeconds) s" }
} } }
Remove-Item asm/x.obj -ErrorAction SilentlyContinue
if ($only -eq 'listing') { exit 0 }
$builds = [ordered] @{
    msvc_native  = @('-DGGML_NATIVE=ON')
    msvc_avx2    = $avx2
    each_native  = @('-DGGML_NATIVE=ON')
    each_avx2    = $avx2
    clang_native = $clang + '-DGGML_NATIVE=ON'
    clang_avx2   = $clang + $avx2
    pins_native  = $clang + '-DGGML_NATIVE=ON'
    pins_avx2    = $clang + $avx2
}
$exe = [ordered] @{}
foreach ($b in $builds.Keys) {
    if (-not $ok['each'] -and $b.StartsWith('each')) { continue }
    $llvm = $b.StartsWith('clang') -or $b.StartsWith('pins')
    $s = Get-Date
    $kit = @('-A', 'x64')
    $t = if ($b.StartsWith('each')) { 'each' } elseif ($b.StartsWith('pins')) { 'pins' } else { 'src' }
    if ($llvm) { $kit = $clang }
    $a = $builds[$b]
    if (-not $llvm) { $a = @('-A', 'x64') + $a }
    cmake -S $t -B $b @a @off > "$b.cfg.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: configure fails"; Get-Content "$b.cfg.txt" -Tail 30; exit 1 }
    Select-String -Path "$b.cfg.txt" -Pattern 'C compiler identification|Adding CPU backend' | ForEach-Object { "$b`: $($_.Line)" }
    cmake --build $b --config Release -j $n --target ggml > "$b.build.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: build fails"; Select-String -Path "$b.build.txt" -Pattern 'error' | Select-Object -First 25 | ForEach-Object { $_.Line }; exit 1 }
    cmake -S kit/bench -B "bench_$b" @kit "-DSRC=$PWD/src" "-DBUILD=$PWD/$b" -DPROGRAMS=kernels > "bench_$b.txt" 2>&1
    cmake --build "bench_$b" --config Release >> "bench_$b.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: the timing does not build"; Get-Content "bench_$b.txt" -Tail 20; exit 1 }
    $exe[$b] = (Get-ChildItem -Path "bench_$b" -Recurse -Filter 'kernels.exe' | Select-Object -First 1).FullName
    Write-Output "$b`: built in $([int] ((Get-Date) - $s).TotalSeconds) s"
}
foreach ($r in 1..$rounds) {
    $list = @($exe.Keys); if ($r % 2 -eq 0) { [array]::Reverse($list) }
    foreach ($b in $list) { foreach ($t in 1, $n) { & $exe[$b] $t 0.3 2>$null | ForEach-Object { "$b $r $_" }; if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: exit $LASTEXITCODE" } } }
}
exit 0
