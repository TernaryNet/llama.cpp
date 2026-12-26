# clpin.ps1: Microsoft's compiler, the float driver's tile as it is (old) and with bench/clpin.patch (new: a compiler barrier behind each load): AVX2, AVX-512, AVX-512 with BF16; two layers of T-Qwen4's vision encoder (vit.cpp), milliseconds a layer in turns, and the driver's test
param([string] $only = '', [int] $rounds = 4)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "$($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads"
$sets = [ordered] @{ avx2 = @('-DGGML_NATIVE=OFF', '-DGGML_SSE42=ON', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_FMA=ON', '-DGGML_F16C=ON', '-DGGML_BMI2=ON') }
if ($cpu.Name -match '9V74|9V45|8573C|6973P|8370C') { $sets.f32 = @('-DGGML_NATIVE=ON') }
if ($cpu.Name -match '9V74|9V45|8573C|6973P') { $sets.bf16 = @('-DGGML_NATIVE=ON', '-DGGML_AVX512_BF16=ON') }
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
Copy-Item src/tests/test-mul-mat-float.cpp kit/bench/
foreach ($k in $sets.Keys) {
    $set = $sets[$k]
    cmake -S src -B "b_$k" @cl @off @set > cfg.txt 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $k`: configure"; Get-Content cfg.txt -Tail 20; exit 1 }
    Select-String -Path cfg.txt -Pattern 'Adding CPU backend variant' | ForEach-Object { "$k`: $($_.Line)" }
    cmake -S kit/bench -B "v_$k" @cl "-DSRC=$PWD/src" "-DBUILD=$PWD/b_$k" '-DPROGRAMS=vit;test-mul-mat-float' > v.txt 2>&1
    foreach ($t in 'old', 'new') {
        if ($t -eq 'new') { git -C src apply "$PWD/kit/bench/clpin.patch"; if ($LASTEXITCODE -ne 0) { Write-Output '!! the patch does not fit'; exit 1 } }
        cmake --build "b_$k" -j $n --target ggml > build.txt 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $k, $t`: build fails"; Select-String -Path build.txt -Pattern 'error' | Select-Object -First 8 | ForEach-Object { $_.Line }; exit 1 }
        $obj = (Get-ChildItem -Path "b_$k" -Recurse -Filter 'mul-mat-float.cpp.obj' | Select-Object -First 1).FullName
        $d = dumpbin /nologo /disasm:nobytes $obj | Select-String 'vdpbf16ps|vfmadd\d+ps'
        Write-Output "$k, $t`: $($d.Count) products in the driver, $(@($d | Where-Object { $_.Line -match '\[' }).Count) of them read memory"
        Get-ChildItem -Path "v_$k" -Recurse -Filter '*.exe' | Remove-Item
        cmake --build "v_$k" >> v.txt 2>&1
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $k, $t`: the tests do not build"; Get-Content v.txt -Tail 20; exit 1 }
        foreach ($p in 'vit', 'test-mul-mat-float') { Copy-Item (Get-ChildItem -Path "v_$k" -Recurse -Filter "$p.exe" | Select-Object -First 1).FullName "${p}_${k}_$t.exe" }
        $exe["msvc_${k}_$t"] = "$PWD/vit_${k}_$t.exe"
        $o = & "./test-mul-mat-float_${k}_$t.exe" 2>&1
        Write-Output "$k, $t`: test-mul-mat-float exit $LASTEXITCODE, $($o | Select-Object -Last 1)"
    }
    git -C src apply -R "$PWD/kit/bench/clpin.patch"
}
$names = @($exe.Keys)
foreach ($r in 1..$rounds) { foreach ($i in 0..($names.Count - 1)) { $t = $names[$(if ($r % 2) { $i } else { $names.Count - 1 - $i })]; foreach ($k in 1, ([int] ($n/2)), $n) { $o = & $exe[$t] $k 1024 2 2 2>$null; if ($LASTEXITCODE -ne 0) { "!! $t ends with $LASTEXITCODE" }; "$t $r $o" } } }
$env:GGML_FORK_PROF = '1'
foreach ($t in $names) { Write-Output "-- $t, 1 thread"; & $exe[$t] 1 1024 2 1 2>&1 | Select-String 'FORK_PROF op' | Select-Object -First 6 | ForEach-Object { $_.Line } }
exit 0
