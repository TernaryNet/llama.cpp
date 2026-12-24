# full.ps1 <tree>: the default build with Visual Studio, as the build documentation has it: every error
param([string] $tree)
$n = [int] $env:NUMBER_OF_PROCESSORS
Write-Output "$tree $(git -C src rev-parse --short=9 HEAD), $((Get-CimInstance Win32_Processor).Name)"
cmake -S src -B build > cfg.txt 2>&1
if ($LASTEXITCODE -ne 0) { Write-Output '!! configure fails'; Get-Content cfg.txt -Tail 30; exit 1 }
Select-String -Path cfg.txt -Pattern 'compiler identification|Adding CPU backend|GGML_VERSION|CMake Warning' | ForEach-Object { $_.Line }
cmake --build build --config Release -j $n > build.txt 2>&1
$e = $LASTEXITCODE
Write-Output "cmake --build: exit $e"
Select-String -Path build.txt -Pattern '\): (fatal )?error |: error (C|LNK|MSB)\d+' | ForEach-Object { ($_.Line -replace '\[[^\]]*\]$', '').Trim() } | Sort-Object -Unique | Select-Object -First 80
Write-Output "programs built: $((Get-ChildItem -Path build/bin/Release -Filter *.exe -ErrorAction SilentlyContinue).Count)"
exit $e
