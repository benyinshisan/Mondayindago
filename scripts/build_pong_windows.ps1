param([Parameter(Mandatory=$true)][string]$Python, [Parameter(Mandatory=$true)][string]$BuildRoot)
$ErrorActionPreference = 'Stop'
$BuildRoot = [IO.Path]::GetFullPath($BuildRoot)
New-Item -ItemType Directory -Force -Path $BuildRoot | Out-Null
function Download-Checked($Url,$Name,$Sha) {
    $Dest = Join-Path $BuildRoot $Name
    if (-not (Test-Path -LiteralPath $Dest)) { Invoke-WebRequest -Uri $Url -OutFile $Dest }
    if ((Get-FileHash -LiteralPath $Dest -Algorithm SHA256).Hash.ToLower() -ne $Sha) { throw "Hash mismatch: $Name" }
    return $Dest
}
$Compiler = Download-Checked 'https://github.com/skeeto/w64devkit/releases/download/v2.12.0/w64devkit-x64-2.12.0.7z.exe' 'w64devkit.7z.exe' '1d4842404cc394b15e49978707e8995c8ba29da366bcd2c34561381ddd556d5e'
$Zlib = Download-Checked 'https://zlib.net/fossils/zlib-1.3.1.tar.gz' 'zlib.tar.gz' '9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23'
$Deps = Join-Path $BuildRoot 'deps'
& $Python -m pip install --target $Deps --no-deps cmake==3.31.10 pettingzoo==1.28.0 pygame-ce==2.5.7
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
& $Python -m pip download multi-agent-ale-py==0.1.12 --no-deps --no-binary :all: --no-build-isolation -d $BuildRoot
if ($LASTEXITCODE) { throw 'Source download failed' }
$Source = Join-Path $BuildRoot 'multi_agent_ale_py-0.1.12.tar.gz'
if ((Get-FileHash $Source).Hash.ToLower() -ne '4198102669333788cad3c749f208dd941d52b3a39e5c6e16caeec10b0c9c53aa') { throw 'ALE source hash mismatch' }
Start-Process -FilePath $Compiler -ArgumentList '-y',('-o' + $BuildRoot) -WindowStyle Hidden -Wait
& tar -xf $Zlib -C $BuildRoot
& tar -xf $Source -C $BuildRoot
$OldPath = $env:PATH
try {
    $env:PATH = (Join-Path $BuildRoot 'w64devkit/bin') + ';' + $OldPath
    $Cmake = Join-Path $Deps 'cmake/data/bin/cmake.exe'
    $Zsrc = Join-Path $BuildRoot 'zlib-1.3.1'
    $Zbuild = Join-Path $BuildRoot 'zlib-build'
    & $Cmake -S $Zsrc -B $Zbuild -G 'MinGW Makefiles' -DCMAKE_BUILD_TYPE=Release
    if ($LASTEXITCODE) { throw 'zlib configuration failed' }
    & $Cmake --build $Zbuild -j 8
    if ($LASTEXITCODE) { throw 'zlib build failed' }
    Copy-Item (Join-Path $Zbuild 'zconf.h') (Join-Path $Zsrc 'zconf.h') -Force
    $Asrc = Join-Path $BuildRoot 'multi_agent_ale_py-0.1.12'
    $Abuild = Join-Path $BuildRoot 'ale-build'
    & $Cmake -S $Asrc -B $Abuild -G 'MinGW Makefiles' -DCMAKE_BUILD_TYPE=Release -DBUILD_CPP_LIB=OFF -DBUILD_C_LIB=ON -DUSE_SDL=OFF ('-DZLIB_LIBRARY=' + (Join-Path $Zbuild 'libzlibstatic.a')) ('-DZLIB_INCLUDE_DIR=' + $Zsrc) '-DCMAKE_SHARED_LINKER_FLAGS=-static-libgcc -static-libstdc++'
    if ($LASTEXITCODE) { throw 'ALE configuration failed' }
    & $Cmake --build $Abuild -j 8
    if ($LASTEXITCODE) { throw 'ALE build failed' }
    $Module = Join-Path $Deps 'multi_agent_ale_py'
    New-Item -ItemType Directory -Force -Path $Module | Out-Null
    Copy-Item (Join-Path $Asrc 'multi_agent_ale_py/*') $Module -Recurse -Force
    Copy-Item (Join-Path $Abuild 'src/libale_c.dll') (Join-Path $Module 'ale_c.dll') -Force
    Write-Output "Add this directory to PYTHONPATH: $Deps"
} finally { $env:PATH = $OldPath }
