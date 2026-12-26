# build.ps1: ./src with the toolchain file of the ready-made programs; FLAGS=exact leaves out -ffp-model=fast. TESTS: the
# test programs, or none for the tests of the CPU backend that the tree has
$known = 'test-fork-repack', 'test-fork-vec-dot', 'test-cpu-ops-exact', 'test-cpu-fusion', 'test-mul-mat-float', 'test-barrier', 'test-quantize-fns', 'test-llama-archs', 'test-backend-ops'
$tests = if ($env:TESTS) { $env:TESTS.Split(' ', [StringSplitOptions]::RemoveEmptyEntries) } else { $known }
$tests = @($tests | Where-Object { Test-Path "src/tests/$_.cpp" })
$n = [int] $env:NUMBER_OF_PROCESSORS
Write-Output "$((Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()), $n processors"
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" arm64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$chain = "$PWD/src/cmake/arm64-windows-llvm.cmake"
if ($env:FLAGS -eq 'exact') {
    $text = (Get-Content $chain -Raw).Replace(' -ffp-model=fast -fno-finite-math-only', '')
    if ($text -match 'ffp-model') { Write-Output 'the flags are not as expected'; exit 1 }
    $chain = "$PWD/exact.cmake"
    Set-Content -Path $chain -Value $text
}
Get-Content $chain | Select-String 'arch_c_flags "'
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=$chain" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON `
    -DGGML_NATIVE=OFF -DGGML_OPENMP=ON -DGGML_OPENMP_FETCH=ON -DLLAMA_BUILD_EXAMPLES=OFF > cfg.txt 2>&1
if ($LASTEXITCODE -ne 0) { Write-Output 'configure fails'; Get-Content cfg.txt -Tail 40; exit 1 }
Select-String -Path cfg.txt -Pattern 'compiler identification|CPU backend|OpenMP|ARM' | ForEach-Object { $_.Line }
$json = Get-Content build/compile_commands.json -Raw | ConvertFrom-Json
Write-Output 'the compile command of repack-fork.cpp:'
($json | Where-Object { $_.file -like '*repack-fork.cpp' } | Select-Object -First 1).command
Write-Output 'what the compiler defines with these flags:'
$arch = [regex]::Match((Get-Content $chain -Raw), 'arch_c_flags "([^"]*)"').Groups[1].Value.Split(' ')
Set-Content -Path empty.c -Value ''
clang --target=arm64-pc-windows-msvc @arch -dM -E empty.c | Select-String '__ARM_FEATURE_(SVE|DOTPROD|MATMUL_INT8|BF16|FP16|FMA)|__ARM_ARCH |_MSC_VER |__GNUC__|__FAST_MATH__|__FINITE_MATH' | ForEach-Object { "  $($_.Line)" }
cmake --build build -j $n --target $tests > build.txt 2>&1
$bad = $LASTEXITCODE
New-Item -ItemType Directory -Force -Path out > $null
Copy-Item cfg.txt, build.txt out
Write-Output "the build: exit $bad, $((Select-String -Path build.txt -Pattern 'warning:').Count) warnings"
Select-String -Path build.txt -Pattern 'error:|error LNK|undefined symbol' | Select-Object -First 40 | ForEach-Object { $_.Line }
Set-Content -Path tests.txt -Value ($tests -join ' ')
exit $bad
