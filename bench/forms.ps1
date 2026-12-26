# forms.ps1: forms.cpp with Visual Studio's compiler: how many instructions, stack accesses and calls each way of writing the loops costs. asm/ has the listings
param([string] $only = '')
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
New-Item -ItemType Directory -Force asm > $null
foreach ($arch in 'AVX512', 'AVX2') { foreach ($form in 0, 3, 6) { foreach ($tile in 2, 3, 4, 5) {
    $l = "asm/forms.$form.$arch.$tile.asm"
    $o = & cl /nologo /c /O2 /Ob2 /DNDEBUG /std:c++17 /EHsc "/arch:$arch" "/DFORM=$form" "/DTILE=$tile" /FA "/Fa$l" "/Foasm/x.obj" kit/bench/forms.cpp 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "$arch form $form`: does not compile"; $o | Select-Object -First 6 | ForEach-Object { "    $_" }; continue }
    $f = ''; $c = @{}
    foreach ($line in (Get-Content $l)) {
        if ($line -match '^(\S+)\s+PROC') { $f = $matches[1]; $c[$f] = @(0, 0, 0) } elseif ($line -match '^\S+\s+ENDP') { $f = '' } elseif ($f -and $line -match '^\t[a-z]') {
            $c[$f][0]++; if ($line -match '\[(rsp|rbp)|\$\w*\[rsp|\$\w*\[rbp') { $c[$f][1]++ }; if ($line -match '^\tcall') { $c[$f][2]++ } }
    }
    foreach ($k in $c.Keys) { if ($k -notin 'one', 'tile') { continue } "{0,-7} form {1} columns {6}  {2,-5} {3,5} instructions {4,4} on the stack {5,3} calls" -f $arch, $form, $k, $c[$k][0], $c[$k][1], $c[$k][2], $tile }
} } }
exit 0
