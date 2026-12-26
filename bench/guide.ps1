# guide.ps1: ./base and ./next (the repair of cmake/x64-windows-llvm.cmake) on the same Windows machine
#   1. the release's own configuration of windows-cpu / x64: every compiler command before and after
#   2. the two commands of docs/build.md for clang: which instruction sets the programs have, the tests of the kernels, and T-Qwen4: tokens a second
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "$($cpu.Name.Trim()), $n hardware threads"
foreach ($t in 'base', 'next') { Write-Output "$t $(git -C $t log -1 --format='%h %s')" }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
$root = "$PWD"
$from = 'https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF/resolve/abeb088ec5102aa0118b80a5aa299d856f658d2e'
New-Item -ItemType Directory -Force "$root\model" > $null
$files = 'T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf', 'T-Qwen4-35B-A3B-8.9GB-00002-of-00002.gguf'
$get = foreach ($f in $files) { Start-Process curl.exe -ArgumentList '-sSfL', '--retry', '3', '-o', "$root\model\$f", "$from/$f" -NoNewWindow -PassThru }
$bad = 0

Write-Output '== the release: windows-cpu / x64'
$cmds = @{}
foreach ($t in 'base', 'next') {
    Set-Location "$root\$t"
    cmake -S . -B rel -G 'Ninja Multi-Config' -D CMAKE_TOOLCHAIN_FILE=cmake/x64-windows-llvm.cmake -DLLAMA_BUILD_BORINGSSL=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_OPENMP=ON -DGGML_OPENMP_FETCH=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DGGML_RPC=ON -DLLAMA_CONNECT=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON > "$root\rel_$t.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: configure fails"; Get-Content "$root\rel_$t.txt" -Tail 20; $bad = 1; continue }
    $v = @(Select-String -Path "$root\rel_$t.txt" -Pattern 'Adding CPU backend variant' | ForEach-Object { $_.Line })
    Write-Output "$t`: $(Select-String -Path rel/CMakeCache.txt -Pattern '^GGML_NATIVE:' | ForEach-Object { $_.Line }), $($v.Count) variants: $(($v | ForEach-Object { ($_ -split 'variant ')[1] -replace '^ggml-cpu-([^:]*):.*', '$1' }) -join ' ')"
    # (the tree's own name, its commit and the order apart)
    $cmds[$t] = @((Get-Content rel/compile_commands.json -Raw | ConvertFrom-Json) | ForEach-Object { ($_.command -replace [regex]::Escape("$root\$t"), 'TREE' -replace [regex]::Escape(("$root\$t" -replace '\\', '/')), 'TREE' -replace [regex]::Escape(("$root\$t" -replace '\\', '\\')), 'TREE') } | Sort-Object)
}
Set-Location $root
if ($cmds.Count -eq 2) {
    $d = @(Compare-Object $cmds['base'] $cmds['next'])
    Write-Output "compiler commands: $($cmds['base'].Count) before, $($cmds['next'].Count) after, $($d.Count) lines differ"
    $d | Select-Object -First 6 | ForEach-Object { "$($_.SideIndicator) $($_.InputObject.Substring(0, [Math]::Min(600, $_.InputObject.Length)))" }
    if ($d.Count) { $bad = 1 }
}

Write-Output '== the guide: cmake --preset x64-windows-llvm-release, cmake --build build-x64-windows-llvm-release'
foreach ($t in 'base', 'next') {
    Set-Location "$root\$t"
    cmake --preset x64-windows-llvm-release > "$root\cfg_$t.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: configure fails"; Get-Content "$root\cfg_$t.txt" -Tail 20; $bad = 1; continue }
    Select-String -Path "$root\cfg_$t.txt" -Pattern 'Adding CPU backend|Found OpenMP_CXX' | ForEach-Object { "$t`: $($_.Line)" }
    cmake --build build-x64-windows-llvm-release --target llama-bench llama-server test-fork-repack test-cpu-ops-exact > "$root\build_$t.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: build fails"; Select-String -Path "$root\build_$t.txt" -Pattern 'error' | Select-Object -First 3 | ForEach-Object { $_.Line.Substring(0, [Math]::Min(300, $_.Line.Length)) }; $bad = 1; continue }
    foreach ($x in 'test-fork-repack', 'test-cpu-ops-exact') { $o = & "./build-x64-windows-llvm-release/bin/$x.exe" 2>$null; Write-Output "$t`: $x`: exit $LASTEXITCODE, $($o | Select-Object -Last 1)" }
}
Set-Location $root
$get | Wait-Process
# (the program without instruction sets takes ten minutes: once)
foreach ($r in 1..3) {
    foreach ($t in 'base', 'next') {
        if ($t -eq 'base' -and $r -gt 1) { continue }
        $o = & "./$t/build-x64-windows-llvm-release/bin/llama-bench.exe" -m "model/$($files[0])" --ple "model/$($files[1])" --repack 1 -t $n -p 512 -n 32 -r 1 -o csv 2> err.txt
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: exit $LASTEXITCODE"; Get-Content err.txt -Tail 3; $bad = 1; continue }
        foreach ($q in ($o | ConvertFrom-Csv)) { "{0} round {1}: {2,-6} {3,8:f2} tokens a second" -f $t, $r, $(if ([int] $q.n_prompt) { 'prompt' } else { 'token' }), [double] $q.avg_ts }
    }
}
exit $bad
