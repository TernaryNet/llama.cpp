# loadmode.ps1: T-Qwen4 (a file of 10 GB) on a machine with 16 GB: the first prompts and tokens after loading, and what went through the page file.
#   as_is: the weights are copied out of the mapped file and packed for the processor. norepack: --repack 0. none, dio: --load-mode, the file is read, not mapped.
#   release: as_is with bench/drop.patch, which gives the file's pages back after each copy
param([string] $only = '', [int] $rounds = 3)
$n = [int] $env:NUMBER_OF_PROCESSORS
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$os = Get-CimInstance Win32_OperatingSystem
$drives = @(Get-PSDrive -PSProvider FileSystem | Where-Object { $_.Free -gt 1GB } | Sort-Object Free -Descending)
Write-Output "$($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $n hardware threads, $([math]::Round($os.TotalVisibleMemorySize/1MB, 1)) GB of memory, $([math]::Round($os.FreePhysicalMemory/1MB, 1)) free; free: $(($drives | ForEach-Object { "$($_.Name): $([int] ($_.Free/1GB)) GB" }) -join ', ')"
Get-CimInstance Win32_PageFileUsage | ForEach-Object { Write-Output "page file $($_.Name): $($_.AllocatedBaseSize) MB" }
Write-Output "next $(git -C next log -1 --format='%h %s')"
$from = 'https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF/resolve/abeb088ec5102aa0118b80a5aa299d856f658d2e'
$d = "$($drives[0].Name):\model"
if ($drives[0].Free -lt 36GB) { Write-Output '!! not enough room for the model'; exit 1 }
New-Item -ItemType Directory -Force $d > $null
$get = foreach ($f in @('ple.gguf', 'T-Qwen4-35B-A3B-8.9GB-00002-of-00002.gguf'), @('model.gguf', 'T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf')) { Start-Process curl.exe -ArgumentList '-sSfL', '--retry', '3', '-o', "$d\$($f[0])", "$from/$($f[1])" -NoNewWindow -PassThru }
git -C next worktree add -q "$PWD/drop" HEAD
git -C drop apply "$PWD/kit/bench/drop.patch"
if ($LASTEXITCODE -ne 0) { Write-Output '!! drop.patch does not fit'; exit 1 }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" x64 > nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
$exe = @{}
foreach ($t in 'next', 'drop') {
    # (the runtime of OpenMP comes over the network, which fails now and then)
    foreach ($try in 1..4) {
        cmake -S $t -B "b_$t" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=$PWD/$t/cmake/x64-windows-llvm.cmake" -DGGML_NATIVE=ON -DGGML_OPENMP_FETCH=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF > "$t.cfg.txt" 2>&1
        if ($LASTEXITCODE -eq 0) { break }; Start-Sleep 30
    }
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: configure fails"; Get-Content "$t.cfg.txt" -Tail 30; exit 1 }
    cmake --build "b_$t" -j $n --target llama-bench > "$t.build.txt" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Output "!! $t`: build fails"; Select-String -Path "$t.build.txt" -Pattern 'error' | Select-Object -First 20 | ForEach-Object { $_.Line }; exit 1 }
    $exe[$t] = (Get-ChildItem -Path "b_$t" -Recurse -Filter 'llama-bench.exe' | Select-Object -First 1).FullName
}
$get | Wait-Process
foreach ($f in 'ple.gguf', 'model.gguf') { Write-Output "$f`: $([math]::Round((Get-Item "$d\$f").Length/1e9, 1)) GB" }
function pages { $m = Get-CimInstance Win32_PerfRawData_PerfOS_Memory; ,@([double] $m.PagesOutputPersec, [double] $m.PagesInputPersec) }
$forms = [ordered] @{ as_is = @('next'); norepack = @('next', '--repack', '0'); none = @('next', '-lm', 'none'); dio = @('next', '-lm', 'dio'); release = @('drop') }
$bad = 0
foreach ($r in 1..$rounds) {
    $names = @($forms.Keys); $k = ($r - 1)*2 % $names.Count; $names = @($names[$k..($names.Count - 1)]) + @(if ($k) { $names[0..($k - 1)] })
    foreach ($f in $names) {
        if ($only -and $only.Split(' ') -notcontains $f) { continue }
        $a = $forms[$f]; $p0 = pages; $s = Get-Date
        $o = & $exe[$a[0]] -m "$d\model.gguf" --ple "$d\ple.gguf" -ub 512 -r 3 -p 512 -n 32 -t $n --no-warmup -o jsonl @($a | Select-Object -Skip 1) 2> err.txt
        if ($LASTEXITCODE -ne 0) { Write-Output "!! $f`: exit $LASTEXITCODE"; Get-Content err.txt -Tail 5; $bad = 1; continue }
        $wall = ((Get-Date) - $s).TotalSeconds; $p1 = pages; $run = 0.0; $text = ''
        foreach ($l in $o) {
            $j = $l | ConvertFrom-Json
            foreach ($t in $j.samples_ns) { $run += $t/1e9 }
            $text += "  $(if ($j.n_prompt) { 'prompt' } else { 'token' })$(-join ($j.samples_ts | ForEach-Object { ' {0,6:f1}' -f $_ }))"
        }
        "{0} {1,-9} load {2,5:f0} s{3}  page file: written {4,5:f1} GB, read from disk {5,5:f1} GB" -f $r, $f, ($wall - $run), $text, (($p1[0] - $p0[0])*4096/1e9), (($p1[1] - $p0[1])*4096/1e9)
    }
}
exit $bad
