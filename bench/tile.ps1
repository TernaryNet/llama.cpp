# tile.ps1 [processor]: the AVX2 tile of four columns with its data in the first-level cache: nanoseconds a chunk, built with clang and with Visual Studio's compiler, before and with bench/more.patch
param([string] $only = '')
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "processor: $($cpu.Name.Trim()), $n hardware threads"
if ($only -and $cpu.Name -notmatch $only) { exit 0 }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
foreach ($x in 'each', 'more') { git -C src worktree add -q "$PWD/$x" HEAD; git -C $x apply "$PWD/kit/bench/$x.patch"; if ($LASTEXITCODE -ne 0) { Write-Output "!! $x.patch does not fit"; exit 1 } }
$avx2 = '-DGGML_NATIVE=OFF', '-DGGML_SSE42=ON', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_FMA=ON', '-DGGML_F16C=ON', '-DGGML_BMI2=ON'
$off = '-DBUILD_SHARED_LIBS=OFF', '-DGGML_OPENMP=OFF', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_TESTS=OFF'
cmake -S src -B lib -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=$PWD/src/cmake/x64-windows-llvm.cmake" @avx2 @off > cfg.txt 2>&1
cmake --build lib -j $n --target ggml > build.txt 2>&1
if ($LASTEXITCODE -ne 0) { Write-Output '!! build fails'; Get-Content build.txt -Tail 5; exit 1 }
$libs = (Get-ChildItem lib -Recurse -Include 'ggml-cpu.lib', 'ggml-base.lib', 'ggml.lib').FullName
$d = '-DNDEBUG', '-DGGML_USE_CPU_REPACK', '-D_CRT_SECURE_NO_WARNINGS'
foreach ($t in 'src', 'each', 'more') {
    $i = "-I$t/ggml/src", "-I$t/ggml/src/ggml-cpu", "-I$t/ggml/include"
    # (beside the kernels, which it includes)
    Copy-Item kit/bench/tile.cpp "$t/ggml/src/ggml-cpu/tile.cpp"
    clang++ -O3 -std=c++17 -mavx2 -mfma -mf16c -mbmi2 -D_DLL -D_MT -Xclang --dependent-lib=msvcrt @d @i "$t/ggml/src/ggml-cpu/tile.cpp" -o "clang_$t.exe" @libs -ladvapi32 2> "clang_$t.txt"
    if ($LASTEXITCODE -ne 0) { Write-Output "!! clang $t"; Get-Content "clang_$t.txt" | Select-Object -First 8 }
    cl /nologo /O2 /Ob2 /std:c++17 /EHsc /MD /arch:AVX2 @d @i "$t/ggml/src/ggml-cpu/tile.cpp" "/Fe:msvc_$t.exe" @libs advapi32.lib > "msvc_$t.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! msvc $t"; Get-Content "msvc_$t.txt" | Select-Object -First 8 }
}
foreach ($r in 1, 2) { foreach ($c in 'clang', 'msvc') { foreach ($t in 'src', 'each', 'more') { if (Test-Path "${c}_$t.exe") { & "./${c}_$t.exe" | ForEach-Object { "$c $t $r  $_" } } } } }
exit 0
