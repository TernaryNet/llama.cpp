# amx.ps1: the clang build of docs/build.md for a processor with AMX: ./next as it is, and with the one commit of pull request 62 (the AMX buffer's memory goes back to its own allocator): how the programs end
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
$amx = @('' | & clang -march=native -dM -E -x c - | Select-String 'AMX').Count
Write-Output "$($cpu.Name.Trim()), $n hardware threads, $amx macros of AMX with -march=native"
if (-not $amx) { exit 0 }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"
$from = 'https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF/resolve/abeb088ec5102aa0118b80a5aa299d856f658d2e'
New-Item -ItemType Directory -Force model > $null
$files = 'T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf', 'T-Qwen4-35B-A3B-8.9GB-00002-of-00002.gguf'
$get = foreach ($f in $files) { Start-Process curl.exe -ArgumentList '-sSfL', '--retry', '3', '-o', "$PWD\model\$f", "$from/$f" -NoNewWindow -PassThru }
git -C next worktree add -q "$PWD/with62" HEAD
git -C with62 fetch -q origin a54e9a8cd71ec9e1aa8a3679fa27d3ab4fa598ac
git -C with62 -c user.name=scratch -c user.email=scratch@localhost cherry-pick FETCH_HEAD > $null
if ($LASTEXITCODE -ne 0) { Write-Output '!! the commit does not fit'; exit 1 }
$root = "$PWD"; $bad = 0
foreach ($t in 'next', 'with62') {
    Set-Location "$root\$t"
    foreach ($try in 1..4) { cmake --preset x64-windows-llvm-release > "$root\cfg_$t.txt" 2>&1; if ($LASTEXITCODE -eq 0) { break }; Start-Sleep 30 }
    cmake --build build-x64-windows-llvm-release --target llama-bench test-thread-safety > "$root\build_$t.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: build fails"; Get-Content "$root\build_$t.txt" -Tail 5; $bad = 1 }
}
Set-Location $root
$get | Wait-Process
foreach ($r in 1..3) { foreach ($t in 'next', 'with62') {
    $o = & "./$t/build-x64-windows-llvm-release/bin/llama-bench.exe" -m "model/$($files[0])" --ple "model/$($files[1])" --repack 1 -t $n -p 64 -n 8 -r 1 -o csv 2> err.txt
    $e = $LASTEXITCODE
    Write-Output "$t round $r`: exit 0x$('{0:x8}' -f $e) $(($o | ConvertFrom-Csv | ForEach-Object { '{0:f1}' -f [double] $_.avg_ts }) -join ' | ') tokens a second"
    if ($t -eq 'with62' -and $e -ne 0) { $bad = 1 }
} }
exit $bad
