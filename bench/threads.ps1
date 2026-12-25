# threads.ps1 <tree>: the default number of threads of llama-bench on this machine, beside what Windows says of its cores
param($tree)
$ErrorActionPreference = "Stop"
Get-CimInstance Win32_Processor | Format-List Name, NumberOfCores, NumberOfLogicalProcessors
@'
#include <windows.h>
#include <cstdio>
#include <map>
#include <vector>
int main() {
    DWORD n = 0; GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &n);
    std::vector<char> b(n); GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) b.data(), &n);
    std::map<int, int> c;
    for (DWORD at = 0; at < n; ) { auto * i = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (b.data() + at); c[i->Processor.EfficiencyClass]++; at += i->Size; }
    for (auto & x : c) printf("class %d: %d cores\n", x.first, x.second);
}
'@ | Set-Content classes.cpp
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" && cl /nologo /EHsc /std:c++17 classes.cpp && classes.exe"
# clang, as the ready-made programs have it
choco install llvm --version=22.1.8 -y | Select-Object -Last 1
@"
call "$vs\VC\Auxiliary\Build\vcvars64.bat"
set "PATH=C:\Program Files\LLVM\bin;%PATH%"
cmake -S src -B b -G "Ninja Multi-Config" -D CMAKE_TOOLCHAIN_FILE=cmake/x64-windows-llvm.cmake -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF || exit /b 1
cmake --build b --config Release --target llama-bench -j 4 || exit /b 1
"@ | Set-Content build.cmd
cmd /c build.cmd | Select-Object -Last 6
if ($LASTEXITCODE -ne 0) { exit 1 }
Write-Output "== $tree"
& (Get-ChildItem -Recurse b -Filter llama-bench.exe | Select-Object -First 1).FullName --help | Select-String "threads <n>"
