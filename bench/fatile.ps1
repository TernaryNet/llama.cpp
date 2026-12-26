# fatile.ps1 [processor]: attention alone (fa.cpp) with ./src as it is (old) and with bench/fatile.patch (new: every value of a tile is loaded once): clang for AVX2, and GCC 13 (the one of many Linux PCs) for AVX2 and for this processor, microseconds in turns, and a hash of the output
param([string] $only = '', [int] $rounds = 4)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "$($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads"
if ($only -and $cpu.Name -notmatch $only) { exit 0 }
choco install mingw --version=13.2.0 -y --allow-downgrade > choco.txt 2>&1
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$gcc = (Get-ChildItem -Path 'C:\ProgramData\mingw64' -Recurse -Filter 'g++.exe' -ErrorAction SilentlyContinue | Select-Object -First 1).DirectoryName
if (-not $gcc) { Write-Output '!! no GCC 13'; Get-Content choco.txt -Tail 5; exit 1 }
$env:PATH = "C:\Program Files\LLVM\bin;$gcc;$env:PATH"
if (-not (Test-Path "$gcc\g++.exe")) { Write-Output '!! no GCC here'; exit 1 }
& "$gcc\g++.exe" --version | Select-Object -First 1
$off = '-DBUILD_SHARED_LIBS=OFF', '-DGGML_OPENMP=OFF', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_TESTS=OFF'
# GCC does not align the stack to 32 or 64 bytes on Windows: the assembler writes every aligned move as an unaligned one, which costs nothing where the address is aligned
$with = @{
    msvc  = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl'
    clang = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$PWD/src/cmake/x64-windows-llvm.cmake"
    gcc   = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_C_COMPILER=$gcc/gcc.exe", "-DCMAKE_CXX_COMPILER=$gcc/g++.exe", '-DCMAKE_C_FLAGS=-Wa,-muse-unaligned-vector-move -D_WIN32_WINNT=0x0601', '-DCMAKE_CXX_FLAGS=-Wa,-muse-unaligned-vector-move -D_WIN32_WINNT=0x0601', '-DCMAKE_EXE_LINKER_FLAGS=-static'
}
$for = @{
    avx2   = '-DGGML_NATIVE=OFF', '-DGGML_SSE42=ON', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_FMA=ON', '-DGGML_F16C=ON', '-DGGML_BMI2=ON'
    native = , '-DGGML_NATIVE=ON'
}
$exe = [ordered] @{}
foreach ($w in 'clang', 'gcc') { foreach ($a in $(if ($w -eq 'clang') { , 'avx2' } else { 'avx2', 'native' })) {
    $how = $with[$w]; $set = $for[$a]; $s = "${w}_$a"
    cmake -S src -B "b_$s" @how @off @set > cfg.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $s`: configure"; Get-Content cfg.txt -Tail 20; exit 1 }
    Select-String -Path cfg.txt -Pattern 'Adding CPU backend variant' | ForEach-Object { "$s`: $($_.Line)" }
    cmake -S kit/bench -B "v_$s" @how "-DSRC=$PWD/src" "-DBUILD=$PWD/b_$s" -DPROGRAMS=fa > v.txt 2>&1
    foreach ($t in 'old', 'new') {
        if ($t -eq 'new') { git -C src apply "$PWD/kit/bench/fatile.patch"; if ($LASTEXITCODE -ne 0) { Write-Output '!! the patch does not fit'; exit 1 } }
        cmake --build "b_$s" -j $n --target ggml > build.txt 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $s, $t`: build fails"; Select-String -Path build.txt -Pattern 'error' | Select-Object -First 8 | ForEach-Object { $_.Line }; exit 1 }
        # MinGW's linker looks for lib<name>.a
        if ($w -eq 'gcc') { Get-ChildItem -Path "b_$s/ggml/src" -Filter 'ggml*.a' | ForEach-Object { Copy-Item $_.FullName "$($_.DirectoryName)/lib$($_.Name)" -Force } }
        "$s, $t`: $((Select-String -Path build.txt -Pattern '^\[\d+/\d+\]').Count) steps"
        Get-ChildItem -Path "v_$s" -Recurse -Filter 'fa.exe' | Remove-Item
        cmake --build "v_$s" >> v.txt 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $s, $t`: the test does not build"; Get-Content v.txt -Tail 20; exit 1 }
        Copy-Item (Get-ChildItem -Path "v_$s" -Recurse -Filter 'fa.exe' | Select-Object -First 1).FullName "fa_${s}_$t.exe"
        $exe["${s}_$t"] = "$PWD/fa_${s}_$t.exe"
    }
    git -C src apply -R "$PWD/kit/bench/fatile.patch"
} }
$names = @($exe.Keys)
foreach ($r in 1..$rounds) { foreach ($i in 0..($names.Count - 1)) { $t = $names[$(if ($r % 2) { $i } else { $names.Count - 1 - $i })]; foreach ($k in 1, ([int] ($n/2))) { & $exe[$t] $k 60 2>$null | ForEach-Object { "$t $_" }; if ($LASTEXITCODE -ne 0) { "!! $t ends with $LASTEXITCODE" } } } }
exit 0
