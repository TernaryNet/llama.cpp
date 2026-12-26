# clang.ps1: the clang that the ready-made programs are built with, as a native Arm program, in front on the path
$ErrorActionPreference = 'Stop'
$version = '22.1.8'
$sha256 = '76f44ef1ba6eeb5a65904e9500f042f588fade49952778ce48f0374daa934396'
$file = Join-Path $env:RUNNER_TEMP 'llvm.exe'
$dir = Join-Path $env:RUNNER_TEMP 'llvm'
curl.exe -sSL --retry 4 -o $file "https://github.com/llvm/llvm-project/releases/download/llvmorg-$version/LLVM-$version-woa64.exe"
if ((Get-FileHash $file -Algorithm SHA256).Hash.ToLower() -ne $sha256) { Write-Output 'the file is not the published one'; exit 1 }
7z x -y "-o$dir" $file > $null
if ($LASTEXITCODE -ne 0) { Write-Output 'the file cannot be unpacked'; exit 1 }
Remove-Item $file
& "$dir\bin\clang.exe" --version
if ($LASTEXITCODE -ne 0) { exit 1 }
"$dir\bin" | Out-File -FilePath $env:GITHUB_PATH -Append
