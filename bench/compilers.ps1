# compilers.ps1: ./src built with Visual Studio's own compiler and with clang, for this processor and for AVX2: the time of single operations (kernels.cpp), in turns.
# Without OpenMP, so that both have the same threads. asm/<build>: the assembler listing of the kernels with Visual Studio's
param([string] $only = '', [int] $rounds = 3)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "processor: $($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads"
Write-Output "src $(git -C src log -1 --format='%h %s')"
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
$avx2 = '-DGGML_NATIVE=OFF', '-DGGML_SSE42=ON', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_FMA=ON', '-DGGML_F16C=ON', '-DGGML_BMI2=ON'
$off = '-DBUILD_SHARED_LIBS=OFF', '-DGGML_OPENMP=OFF', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_TESTS=OFF'
$clang = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$PWD/src/cmake/x64-windows-llvm.cmake"
$builds = [ordered] @{
    msvc_native  = @('-DGGML_NATIVE=ON')
    msvc_avx2    = $avx2
    clang_native = $clang + '-DGGML_NATIVE=ON'
    clang_avx2   = $clang + $avx2
}
$exe = [ordered] @{}
foreach ($b in $builds.Keys) {
    $s = Get-Date
    $kit = @('-A', 'x64')
    if ($b.StartsWith('clang')) {
        $kit = $clang
        # the developer's command prompt, which docs/build.md asks for
        cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
    }
    $a = $builds[$b]
    if (-not $b.StartsWith('clang')) { $a = @('-A', 'x64') + $a }
    cmake -S src -B $b @a @off > "$b.cfg.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: configure fails"; Get-Content "$b.cfg.txt" -Tail 30; exit 1 }
    Select-String -Path "$b.cfg.txt" -Pattern 'C compiler identification|Adding CPU backend' | ForEach-Object { "$b`: $($_.Line)" }
    # Visual Studio's compiler writes a listing beside every object (not while CMake asks for its version)
    if (-not $b.StartsWith('clang')) { $env:CL = '/FAs' }
    cmake --build $b --config Release -j $n --target ggml > "$b.build.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: build fails"; Select-String -Path "$b.build.txt" -Pattern 'error' | Select-Object -First 25 | ForEach-Object { $_.Line }; exit 1 }
    Remove-Item env:CL -ErrorAction SilentlyContinue
    cmake -S kit/bench -B "bench_$b" @kit "-DSRC=$PWD/src" "-DBUILD=$PWD/$b" -DPROGRAMS=kernels > "bench_$b.txt" 2>&1
    cmake --build "bench_$b" --config Release >> "bench_$b.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: the timing does not build"; Get-Content "bench_$b.txt" -Tail 20; exit 1 }
    $exe[$b] = (Get-ChildItem -Path "bench_$b" -Recurse -Filter 'kernels.exe' | Select-Object -First 1).FullName
    if (-not $b.StartsWith('clang')) {
        New-Item -ItemType Directory -Force "asm/$b" > $null
        Get-ChildItem -Path $b -Recurse -Include 'repack-fork.asm', 'ops.asm', 'vec.asm' | Copy-Item -Destination "asm/$b"
        Get-ChildItem "asm/$b" | ForEach-Object { "$b`: $($_.Name) $([int] ($_.Length/1KB)) KB" }
    }
    Write-Output "$b`: built in $([int] ((Get-Date) - $s).TotalSeconds) s"
}
foreach ($r in 1..$rounds) {
    $list = @($exe.Keys); if ($r % 2 -eq 0) { [array]::Reverse($list) }
    foreach ($b in $list) { foreach ($t in 1, $n) { & $exe[$b] $t 0.3 2>$null | ForEach-Object { "$b $r $_" }; if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: exit $LASTEXITCODE" } } }
}
exit 0
