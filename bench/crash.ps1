# crash.ps1 <build> <times> <processor>: ./src with MSVC's own compiler and symbols; test-backend-ops -b CPU as often as that, and the stacks of all threads if it crashes
param([string] $build, [int] $times = 1, [string] $only = '')
$n = [int] $env:NUMBER_OF_PROCESSORS
$p = (Get-CimInstance Win32_Processor).Name.Trim()
Write-Output "$(git -C src log -1 --format='%h %s'), $build, $p, $n hardware threads, $([int] ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)) GB, page file $((Get-CimInstance Win32_PageFileUsage | Measure-Object -Property AllocatedBaseSize -Sum).Sum) MB"
if ($only -and $p -notmatch $only) { Write-Output 'another processor: nothing to do'; exit 0 }
$f = @("-DGGML_NATIVE=$(if ($build -eq 'native') { 'ON' } else { 'OFF' })")
if ($build -ne 'native') { foreach ($x in 'SSE42', 'AVX', 'AVX2', 'FMA', 'F16C', 'BMI2') { $f += "-DGGML_$x=ON" } }
$l = '/DEBUG /OPT:REF /OPT:ICF /INCREMENTAL:NO'
cmake -S src -B build -A x64 @f -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF '-DCMAKE_CXX_FLAGS_RELEASE=/O2 /Ob2 /DNDEBUG /Zi' '-DCMAKE_C_FLAGS_RELEASE=/O2 /Ob2 /DNDEBUG /Zi' "-DCMAKE_SHARED_LINKER_FLAGS_RELEASE=$l" "-DCMAKE_EXE_LINKER_FLAGS_RELEASE=$l" > cfg.txt 2>&1
if ($LASTEXITCODE -ne 0) { Write-Output '!! configure fails'; Get-Content cfg.txt -Tail 30; exit 1 }
Select-String -Path cfg.txt -Pattern 'C compiler identification|Adding CPU backend' | ForEach-Object { $_.Line }
cmake --build build --config Release -j $n --target test-backend-ops > build.txt 2>&1
if ($LASTEXITCODE -ne 0) { Write-Output '!! build fails'; Select-String -Path build.txt -Pattern 'error' | Select-Object -First 20 | ForEach-Object { $_.Line }; exit 1 }
$dumps = "$PWD\dumps"; New-Item -ItemType Directory -Force $dumps > $null
$key = 'HKLM:\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps'
New-Item -Path $key -Force > $null
New-ItemProperty -Path $key -Name DumpFolder -Value $dumps -PropertyType ExpandString -Force > $null
New-ItemProperty -Path $key -Name DumpType -Value 1 -PropertyType DWord -Force > $null
$exe = (Get-ChildItem -Path build -Recurse -Filter 'test-backend-ops.exe' | Select-Object -First 1).FullName
$bad = 0
foreach ($i in 1..$times) {
    $s = Get-Date
    $q = Start-Process -FilePath $exe -ArgumentList 'test', '-b', 'CPU', '-j', "$n" -NoNewWindow -PassThru -RedirectStandardOutput "out$i.txt" -RedirectStandardError "err$i.txt"
    $h = $q.Handle; $peak = 0
    while (-not $q.HasExited) { Start-Sleep -Seconds 2; try { $q.Refresh(); $peak = [Math]::Max($peak, $q.PeakPagedMemorySize64) } catch {} }
    Write-Output "test-backend-ops, run $i`: exit $($q.ExitCode), $([int] ((Get-Date) - $s).TotalSeconds) s, at most $([int] ($peak/1MB)) MB, $((Select-String -Path "out$i.txt" -Pattern 'OK').Count) lines with OK, $((Select-String -Path "out$i.txt" -Pattern 'FAIL').Count) with FAIL"
    if ($q.ExitCode -ne 0) { $bad = 1; Get-Content "out$i.txt" -Tail 6; Get-Content "err$i.txt" -Tail 6 }
}
$cdb = 'C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\cdb.exe'
Start-Sleep -Seconds 5
foreach ($d in Get-ChildItem $dumps -Filter *.dmp) {
    Write-Output "== $($d.Name), $([int] ($d.Length/1KB)) KB"
    if (Test-Path $cdb) { & $cdb -z $d.FullName -y "$PWD\build\bin\Release" -c '.ecxr;kp 40;~*k 25;q' 2>&1 | Select-String -Pattern '^[0-9a-f]{2} |Id:|ExceptionCode|ExceptionAddress|Parameter|!' | Select-Object -First 160 | ForEach-Object { $_.Line } } else { Write-Output "no cdb: $cdb" }
}
exit $bad
