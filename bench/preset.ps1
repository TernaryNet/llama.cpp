# preset.ps1: ./src built on Windows with clang as docs/build.md has it (cmake --preset x64-windows-llvm-release): which instruction sets it has, and the tests of the kernels
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Write-Output "$(git -C src log -1 --format='%h %s'), $($cpu.Name.Trim())"
choco install ninja -y > $null
# the developer's command prompt
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
Set-Location src
cmake --preset x64-windows-llvm-release > ../cfg.txt 2>&1
if ($LASTEXITCODE -ne 0) { Write-Output '!! configure fails'; Get-Content ../cfg.txt -Tail 30; exit 1 }
Select-String -Path ../cfg.txt -Pattern 'C compiler identification|Adding CPU backend|GGML_NATIVE_DEFAULT|OpenMP' | ForEach-Object { $_.Line }
$tests = 'test-fork-repack', 'test-cpu-ops-exact', 'test-fork-vec-dot'
cmake --build build-x64-windows-llvm-release --target (@('llama-server') + $tests) > ../build.txt 2>&1
$bad = $LASTEXITCODE
Write-Output "cmake --build: exit $bad"
if ($bad) { Select-String -Path ../build.txt -Pattern 'error' | Select-Object -First 20 | ForEach-Object { $_.Line } }
foreach ($t in $tests) {
    $s = Get-Date
    $o = & "./build-x64-windows-llvm-release/bin/$t.exe" 2>&1; $e = $LASTEXITCODE; if ($e -ne 0) { $bad = 1 }
    Write-Output "$t`: exit $e, $([int] ((Get-Date) - $s).TotalSeconds) s, $($o | Select-Object -Last 1)"
}
exit $bad
