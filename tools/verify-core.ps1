#Requires -Version 7.3
# Compile and test the extracted public module with only the MoonBit tools
# in PATH. The PowerShell host inspects results but supplies no kernel code.
[CmdletBinding()]
param([string]$Package)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$moon = (Get-Command moon -CommandType Application | Select-Object -First 1).Source
$bin = Split-Path -Parent $moon
$metadata = Get-Content -LiteralPath (Join-Path $root 'moon.mod') -Raw -Encoding utf8
if ($metadata -notmatch '(?m)^version\s*=\s*"([^"]+)"') { throw 'Module version missing' }
$version = $Matches[1]
if (!$Package) {
    Push-Location $root
    try {
        & $moon package
        if ($LASTEXITCODE) { throw 'moon package failed' }
    } finally { Pop-Location }
    $Package = Join-Path $root "_build/publish/bzf0654-coder-moonmetax-$version.zip"
}
$zip = (Resolve-Path -LiteralPath $Package).Path
$run = Join-Path $root ('.moonmetax/core-' + [guid]::NewGuid().ToString('N'))
$module = Join-Path $run 'module'
[IO.Compression.ZipFile]::ExtractToDirectory($zip, $module)
$files = @(Get-ChildItem -LiteralPath $module -Recurse -File -Force)
if ($files.Count -ne 27) { throw "Unexpected package size $($files.Count)" }
foreach ($file in $files) {
    $relative = [IO.Path]::GetRelativePath($module, $file.FullName)
    if ($file.Extension -in @('.py', '.js', '.mjs', '.dll', '.exe', '.so')) {
        throw "Unexpected dependency $relative"
    }
    if ((Get-FileHash -LiteralPath $file.FullName).Hash -ne (Get-FileHash -LiteralPath (Join-Path $root $relative)).Hash) {
        throw "Package differs from checkout at $relative"
    }
}
function Invoke-CoreStage([string]$Name, [string[]]$Arguments) {
    $output = Join-Path $run "$Name.log"
    & $moon @Arguments > $output
    if ($LASTEXITCODE) { throw "Stage $Name failed, see $output" }
    Get-Content -LiteralPath $output -Raw -Encoding utf8
}
$old = @{}
foreach ($key in 'PATH','MOON_HOME','MOON_TOOLCHAIN_ROOT') {
    $old[$key] = [Environment]::GetEnvironmentVariable($key)
}
Push-Location $module
try {
    $env:PATH = $bin
    $env:MOON_HOME = Join-Path $run 'empty-home'
    [void][IO.Directory]::CreateDirectory($env:MOON_HOME)
    if (!$env:MOON_TOOLCHAIN_ROOT) { $env:MOON_TOOLCHAIN_ROOT = Split-Path -Parent $bin }
    $external = @(Get-Command -Name python,python3,node,git -CommandType Application -ErrorAction SilentlyContinue)
    if ($external.Count -gt 0) { throw 'Expected only the MoonBit toolchain in PATH' }
    $null = Invoke-CoreStage 'check' @('check','--target','all','--deny-warn')
    $null = Invoke-CoreStage 'build' @('build','--target','wasm,wasm-gc','--release','--deny-warn')
    $counts = [ordered]@{}
    foreach ($target in 'wasm','wasm-gc') {
        $test = Invoke-CoreStage "test-$target" @('test','--target',$target,'--deny-warn')
        if ($test -notmatch 'Total tests: (\d+), passed: (\d+), failed: 0' -or
            [int]$Matches[1] -ne [int]$Matches[2] -or [int]$Matches[1] -lt 47) {
            throw "Incomplete $target result $test"
        }
        $counts[$target] = [int]$Matches[1]
    }

    $cli = @('run','cmd/main','--target','wasm-gc','--deny-warn','--')
    $spec = '{"kind":"matmul","dtype":"bf16","m":2048,"n":2048,"k":2048,"device":{"name":"metax-c500"},"implementation":"maca_mma","panel_pipeline":"triple"}'
    $compiled = Invoke-CoreStage 'panel' ($cli + $spec) | ConvertFrom-Json -Depth 50
    if (!$compiled.ok -or $compiled.compiler -ne "moonmetax/$version" -or !$compiled.native.enabled -or
        $compiled.native.schedule.shared_estimate_bytes -ne 61440 -or !$compiled.native_source -or
        !$compiled.source -or $compiled.device_validation -ne 'pending') { throw 'Bad panel source' }

    $profile = '{"bandwidth_gbs":1500,"matrix_tflops":220}'
    $plan = Invoke-CoreStage 'analyze' ($cli + @('--analyze',$spec,$profile)) | ConvertFrom-Json -Depth 50
    if (!$plan.ok -or $plan.active_tiles -ne 104 -or $plan.panel_traffic.publications_per_block -ne 21 -or
        $plan.panel_traffic.measured -ne $false) { throw 'Unexpected schedule' }

    $bad = Invoke-CoreStage 'invalid' ($cli + $spec.Replace('metax-c500','metax-c550')) | ConvertFrom-Json
    if ($bad.ok -ne $false -or $bad.error.code -ne 'invalid_contract') { throw 'Wrong target accepted' }

    $summary = [ordered]@{
        version = $version
        zip = (Get-FileHash -LiteralPath $zip).Hash.ToLowerInvariant()
        files = $files.Count
        toolchain_only_path = $true
        tests = $counts
        native_source_generated = $true
        triton_fallback_generated = $true
        active_tiles = $plan.active_tiles
        publications_per_block = $plan.panel_traffic.publications_per_block
        wrong_target_rejected = $true
        device_validation = $compiled.device_validation
    }
} finally {
    Pop-Location
    foreach ($key in $old.Keys) { [Environment]::SetEnvironmentVariable($key, $old[$key]) }
}
$proofDir = Join-Path $root '.moonmetax/review'
[void][IO.Directory]::CreateDirectory($proofDir)
$summary | ConvertTo-Json -Depth 6 -Compress | Tee-Object -FilePath (Join-Path $proofDir 'core-summary.json')
