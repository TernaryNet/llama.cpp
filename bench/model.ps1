# model.ps1: T-Qwen4 on this machine with four builds of the programs, tokens a second in turns, and where the time goes
#   ./base and ./next: two trees. base_msvc, next_msvc: with Visual Studio's own compiler as docs/build.md has it; next_noomp: the same without OpenMP;
#   next_clang: with clang and LLVM's OpenMP, for this processor; next_doc: the same as docs/build.md has it, which CMake takes for a cross build, so it has no more than x86-64 (minutes a turn!); next_own: without OpenMP and with bench/own.patch (threads that wait read, and pause).
#   Every build has the clock of bench/prof.patch, which GGML_FORK_PROF turns on
param([string] $only = '', [int] $rounds = 3)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$os = Get-CimInstance Win32_OperatingSystem
$drives = @(Get-PSDrive -PSProvider FileSystem | Where-Object { $_.Free -gt 1GB } | Sort-Object Free -Descending)
Write-Output "$($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads, $([int] ($os.TotalVisibleMemorySize/1MB)) GB of memory, $($os.Caption); free: $(($drives | ForEach-Object { "$($_.Name): $([int] ($_.Free/1GB)) GB" }) -join ', ')"
Write-Output "base $(git -C base log -1 --format='%h %s')"
Write-Output "next $(git -C next log -1 --format='%h %s')"

# the model comes while the programs are built
$from = 'https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF/resolve/abeb088ec5102aa0118b80a5aa299d856f658d2e'
# the larger file on the drive with the most room; the builds need 4 GB where they are
$room = @{}; foreach ($d in $drives) { $room[$d.Name] = $d.Free/1GB - $(if ($PWD.Path.StartsWith("$($d.Name):")) { 4 } else { 1 }) }
function drive([double] $gb) { $d = $room.Keys | Sort-Object { $room[$_] } -Descending | Select-Object -First 1; if ($room[$d] -lt $gb) { return $null }; $room[$d] -= $gb; New-Item -ItemType Directory -Force "$d`:\model" > $null; "$d`:\model" }
$at = @{}
foreach ($f in @('ple.gguf', 'T-Qwen4-35B-A3B-8.9GB-00002-of-00002.gguf', 20.5), @('model.gguf', 'T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf', 9.5)) {
    $d = drive $f[2]
    if (-not $d) { Write-Output '!! not enough room for the model'; exit 1 }
    $at[$f[0]] = @{ path = "$d\$($f[0])"; url = "$from/$($f[1])" }
}
$t0 = Get-Date
$get = foreach ($f in $at.Values) { Start-Process curl.exe -ArgumentList '-sSfL', '--retry', '3', '-o', $f.path, $f.url -NoNewWindow -PassThru }

$trees = 'base', 'next'
if (-not $only -or $only.Split(' ') -contains 'next_own') {
    $trees += 'own'
    git -C next worktree add -q "$PWD/own" HEAD
    git -C own apply "$PWD/kit/bench/own.patch"
    if ($LASTEXITCODE -ne 0) { Write-Output '!! own.patch does not fit'; exit 1 }
}
foreach ($t in $trees) {
    git -C $t apply "$PWD/kit/bench/prof.patch"
    if ($LASTEXITCODE -ne 0) { Write-Output "!! the clock does not fit $t"; exit 1 }
    $c = "$t/ggml/src/ggml-cpu/ggml-cpu.c"
    $s = [IO.File]::ReadAllText("$PWD/$c")
    $s = $s -replace '(?s)static double fork_prof_now\(void\) \{.*?\n\}', "static double fork_prof_now(void) {`n    return 1e-6*ggml_time_us();`n}"
    [IO.File]::WriteAllText("$PWD/$c", $s)
}
$off = '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_SERVER=OFF'
$builds = [ordered] @{
    base_msvc  = @('-S', 'base')
    next_msvc  = @('-S', 'next')
    next_noomp = @('-S', 'next', '-DGGML_OPENMP=OFF')
    next_own   = @('-S', 'own', '-DGGML_OPENMP=OFF')
    next_clang = @('-S', 'next', '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$PWD/next/cmake/x64-windows-llvm.cmake", '-DGGML_OPENMP_FETCH=ON', '-DGGML_NATIVE=ON')
    next_doc   = @('-S', 'next', '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$PWD/next/cmake/x64-windows-llvm.cmake", '-DGGML_OPENMP_FETCH=ON')
}
if ($only) { foreach ($b in @($builds.Keys)) { if ($only.Split(' ') -notcontains $b) { $builds.Remove($b) } } }
$bench = @{}
foreach ($b in @($builds.Keys)) {
    $s = Get-Date
    $a = $builds[$b]
    if ($b -in 'next_clang', 'next_doc') {
        # the developer's command prompt, which docs/build.md asks for
        $vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
        cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
    }
    foreach ($try in 1..4) {
        cmake @a -B $b @off > "$b.cfg.txt" 2>&1
        # the OpenMP library is downloaded here, and the server does not always answer
        if ($LASTEXITCODE -eq 0 -or $try -eq 4 -or -not (Select-String -Path "$b.cfg.txt" -Pattern 'HTTP response code' -Quiet)) { break }
        Write-Output "$b`: a download failed (try $try)"; Remove-Item -Recurse -Force $b; Start-Sleep 60
    }
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: configure fails"; Get-Content "$b.cfg.txt" -Tail 30; continue }
    Select-String -Path "$b.cfg.txt" -Pattern 'C compiler identification|Adding CPU backend|OpenMP' | ForEach-Object { "$b`: $($_.Line)" }
    cmake --build $b --config Release -j $n --target llama-bench > "$b.build.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: build fails"; Select-String -Path "$b.build.txt" -Pattern 'error' | Select-Object -First 20 | ForEach-Object { $_.Line }; continue }
    $bench[$b] = (Get-ChildItem -Path $b -Recurse -Filter 'llama-bench.exe' | Select-Object -First 1).FullName
    Write-Output "$b`: built in $([int] ((Get-Date) - $s).TotalSeconds) s"
}
$get | Wait-Process
foreach ($f in $at.Values) { if (-not (Test-Path $f.path)) { Write-Output "!! no $($f.path)"; exit 1 }; Write-Output "$($f.path): $([math]::Round((Get-Item $f.path).Length/1e9, 1)) GB" }
Write-Output "the model was here $([int] ((Get-Date) - $t0).TotalSeconds) s after the start at the latest"

$bad = 0
function turn([string] $b, [string[]] $more) {
    $s = Get-Date
    $o = & $bench[$b] -m $at['model.gguf'].path --ple $at['ple.gguf'].path --repack 1 -lm none -ub 512 -r 1 -o csv @more 2> err.txt
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $b`: exit $LASTEXITCODE"; Get-Content err.txt -Tail 5; $script:bad = 1; return }
    foreach ($r in ($o | ConvertFrom-Csv)) { "{0,-10} {1,2} threads  {2,-6} {3,8:f2} tokens a second" -f $b, $r.n_threads, $(if ([int] $r.n_prompt) { 'prompt' } else { 'token' }), [double] $r.avg_ts }
    Write-Output "$b`: $([int] ((Get-Date) - $s).TotalSeconds) s"
}
$names = @($builds.Keys | Where-Object { $bench[$_] })
foreach ($r in 1..$rounds) {
    Write-Output "-- round $r"
    $list = @($names); if ($r % 2 -eq 0) { [array]::Reverse($list) }
    foreach ($b in $list) { turn $b @('-t', "$([int] ($n/2)),$n", '-p', '512', '-n', '32') }
}
$env:GGML_FORK_PROF = '1'
foreach ($w in @('-p', '512', '-n', '0'), @('-p', '0', '-n', '32')) {
    foreach ($b in $names) {
        Write-Output "-- where the time goes: $b, $($w -join ' ')"
        turn $b (@('-t', "$n") + $w)
        Select-String -Path err.txt -Pattern 'FORK_PROF op' | Select-Object -First 24 | ForEach-Object { $_.Line }
    }
}
exit $bad
