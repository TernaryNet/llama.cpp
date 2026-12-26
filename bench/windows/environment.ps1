# environment.ps1: Visual Studio's environment for native Arm builds, for the steps that follow
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
$before = @{}; Get-ChildItem env: | ForEach-Object { $before[$_.Name] = $_.Value }
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" arm64 > nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$' -and $before[$matches[1]] -ne $matches[2] -and $matches[1] -ne 'PATH') { "$($matches[1])=$($matches[2])" | Out-File -FilePath $env:GITHUB_ENV -Append }
}
Write-Output "$((Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()), $env:NUMBER_OF_PROCESSORS processors"
