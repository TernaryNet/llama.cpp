# clbf16.ps1: Microsoft's compiler, a build for this processor as it is (old) and with -DGGML_AVX512_BF16=ON (new), which nothing looks for: two layers of T-Qwen4's vision encoder (vit.cpp), milliseconds a layer in turns, and the float driver's test
param([string] $only = '', [int] $rounds = 4)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "$($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads"
if ($cpu.Name -notmatch '9V74|9V45|8573C|6973P') { exit 0 }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$off = '-DBUILD_SHARED_LIBS=OFF', '-DGGML_OPENMP=OFF', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_TESTS=OFF'
$cl = '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl'
git -C src apply "$PWD/kit/bench/prof.patch"
if ($LASTEXITCODE -ne 0) { Write-Output '!! the clock does not fit'; exit 1 }
$c = "$PWD/src/ggml/src/ggml-cpu/ggml-cpu.c"
[IO.File]::WriteAllText($c, ([IO.File]::ReadAllText($c) -replace '(?s)static double fork_prof_now\(void\) \{.*?\n\}', "static double fork_prof_now(void) {`n    return 1e-6*ggml_time_us();`n}"))
# upstream's pull request 22568: two casts that this compiler does not take
$s = "$PWD/src/ggml/src/ggml-cpu/llamafile/sgemm.cpp"; $x = [IO.File]::ReadAllText($s)
$y = $x.Replace('(__m512bh)_mm512_loadu_ps((const float *)p)', '(__m512bh)_mm512_castps_si512(_mm512_loadu_ps((const float *)p))').Replace('(__m256bh)_mm256_loadu_ps((const float *)p)', '(__m256bh)_mm256_castps_si256(_mm256_loadu_ps((const float *)p))')
if ($x -eq $y) { Write-Output '!! the casts are not there'; exit 1 }
[IO.File]::WriteAllText($s, $y)
$exe = [ordered] @{}
foreach ($t in 'old', 'new') {
    $s = "msvc_native_$t"
    $bf = @(); if ($t -eq 'new') { $bf = @('-DGGML_AVX512_BF16=ON') }
    cmake -S src -B "b_$s" @cl @off -DGGML_NATIVE=ON @bf > cfg.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $s`: configure"; Get-Content cfg.txt -Tail 20; exit 1 }
    Select-String -Path cfg.txt -Pattern 'Adding CPU backend variant' | ForEach-Object { "$s`: $($_.Line)" }
    cmake --build "b_$s" -j $n --target ggml > build.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $s`: build fails"; Select-String -Path build.txt -Pattern 'error' | Select-Object -First 8 | ForEach-Object { $_.Line }; exit 1 }
    Copy-Item src/tests/test-mul-mat-float.cpp kit/bench/
    cmake -S kit/bench -B "v_$s" @cl "-DSRC=$PWD/src" "-DBUILD=$PWD/b_$s" '-DPROGRAMS=vit;test-mul-mat-float' > v.txt 2>&1
    cmake --build "v_$s" >> v.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $s`: the tests do not build"; Get-Content v.txt -Tail 20; exit 1 }
    $exe[$s] = (Get-ChildItem -Path "v_$s" -Recurse -Filter 'vit.exe' | Select-Object -First 1).FullName
    $o = & (Get-ChildItem -Path "v_$s" -Recurse -Filter 'test-mul-mat-float.exe' | Select-Object -First 1).FullName 2>&1
    Write-Output "$s`: test-mul-mat-float exit $LASTEXITCODE, $($o | Select-Object -Last 1)"
}
$names = @($exe.Keys)
foreach ($r in 1..$rounds) { foreach ($i in 0..($names.Count - 1)) { $t = $names[$(if ($r % 2) { $i } else { $names.Count - 1 - $i })]; foreach ($k in 1, ([int] ($n/2)), $n) { $o = & $exe[$t] $k 1024 2 2 2>$null; if ($LASTEXITCODE -ne 0) { "!! $t ends with $LASTEXITCODE" }; "$t $r $o" } } }
$env:GGML_FORK_PROF = '1'
foreach ($t in $names) { Write-Output "-- $t, 1 thread"; & $exe[$t] 1 1024 2 1 2>&1 | Select-String 'FORK_PROF op' | Select-Object -First 6 | ForEach-Object { $_.Line } }
exit 0
