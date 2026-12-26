# release.ps1 [processor]: T-Qwen4 with the programs of a release for Windows on x64 (the flags of its job: every processor's kernels as a library of its own), of ./base and ./next in turns
param([string] $only = '', [int] $rounds = 4)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "$($cpu.Name.Trim()), $n hardware threads"
if ($only -and $cpu.Name -notmatch $only) { exit 0 }
foreach ($t in 'base', 'next') { Write-Output "$t $(git -C $t log -1 --format='%h %s')" }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
$from = 'https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF/resolve/abeb088ec5102aa0118b80a5aa299d856f658d2e'
New-Item -ItemType Directory -Force model > $null
$files = 'T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf', 'T-Qwen4-35B-A3B-8.9GB-00002-of-00002.gguf'
$get = foreach ($f in $files) { Start-Process curl.exe -ArgumentList '-sSfL', '--retry', '3', '-o', "$PWD\model\$f", "$from/$f" -NoNewWindow -PassThru }
$root = "$PWD"
foreach ($t in 'base', 'next') {
    $s = Get-Date
    Set-Location "$root\$t"
    foreach ($try in 1..4) {
        cmake -S . -B rel -G Ninja -DCMAKE_BUILD_TYPE=Release -D CMAKE_TOOLCHAIN_FILE=cmake/x64-windows-llvm.cmake -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_OPENMP=ON -DGGML_OPENMP_FETCH=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF > "$root\cfg_$t.txt" 2>&1
        if ($LASTEXITCODE -eq 0) { break }; Start-Sleep 30
    }
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: configure fails"; Get-Content "$root\cfg_$t.txt" -Tail 20; exit 1 }
    # the libraries of the processors that these machines are, and the program
    $lib = @(Select-String -Path "$root\cfg_$t.txt" -Pattern 'Adding CPU backend variant (ggml-cpu-[a-z0-9]+)' | ForEach-Object { $_.Matches[0].Groups[1].Value })
    cmake --build rel --target llama-bench @lib > "$root\build_$t.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: build fails"; Select-String -Path "$root\build_$t.txt" -Pattern 'error' | Select-Object -First 5 | ForEach-Object { $_.Line }; exit 1 }
    Write-Output "$t`: $($lib.Count) variants, built in $([int] ((Get-Date) - $s).TotalSeconds) s"
}
Set-Location $root
$get | Wait-Process
$bad = 0
foreach ($r in 1..$rounds) { foreach ($t in $(if ($r % 2) { 'base', 'next' } else { 'next', 'base' })) {
    $o = & "./$t/rel/bin/llama-bench.exe" -m "model/$($files[0])" --ple "model/$($files[1])" --repack 1 -lm none -t $n -p 512 -n 32 -r 3 -o jsonl 2> err.txt
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: exit $LASTEXITCODE"; Get-Content err.txt -Tail 3; $bad = 1; continue }
    if ($r -eq 1) { Select-String -Path err.txt -Pattern 'loaded CPU backend' | ForEach-Object { "$t`: $($_.Line -replace '.*[\\/]', '')" } }
    foreach ($l in $o) { $j = $l | ConvertFrom-Json; "$t round $r`: $(if ($j.n_prompt) { 'prompt' } else { 'token' })$(-join ($j.samples_ts | ForEach-Object { ' {0,6:f1}' -f $_ }))" }
} }
exit $bad
