#requires -Version 7.3
# Run after build.mjs. Verification never executes the checked-in HTML.
[CmdletBinding()]
param([switch]$Create)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$outputDir = Join-Path $root '.moonmetax/review'
$target = Join-Path $root 'docs/demo.zip'
$names = @('demo.html', 'browser-build.json')
$encoding = [Text.UTF8Encoding]::new($false, $true)
$local = Get-Content -LiteralPath (Join-Path $outputDir $names[1]) -Raw -Encoding utf8 | ConvertFrom-Json

function Get-ContentDigest([byte[]] $Bytes) {
  [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($Bytes)).ToLowerInvariant()
}

# Build in memory, verify the complete result and only then replace the file.
$buffer = [IO.MemoryStream]::new()
try {
  if ($Create) {
    $writer = [IO.Compression.ZipArchive]::new($buffer, 'Create', $true)
    try {
      foreach ($name in $names) {
        $entry = $writer.CreateEntry($name, 'Optimal')
        $entry.LastWriteTime = [DateTimeOffset]::new(2026, 12, 1, 0, 0, 0, [TimeSpan]::Zero)
        $stream = $entry.Open()
        try { $stream.Write([IO.File]::ReadAllBytes((Join-Path $outputDir $name))) }
        finally { $stream.Dispose() }
      }
    } finally { $writer.Dispose() }
  } else {
    $buffer.Write([IO.File]::ReadAllBytes($target))
  }
  $buffer.Position = 0
  $reader = [IO.Compression.ZipArchive]::new($buffer, 'Read', $true)
  $parts = @{}
  try {
    if ($reader.Entries.Count -ne $names.Count) { throw 'Expected exactly two entries' }
    foreach ($entry in $reader.Entries) {
      $name = $entry.FullName
      if ($name -cnotin $names -or $parts.ContainsKey($name) -or $entry.Length -gt 16MB) {
        throw "Unexpected entry $name"
      }
      $stream = $entry.Open()
      try {
        $bytes = [byte[]]::new($entry.Length)
        $stream.ReadExactly($bytes, 0, $bytes.Length)
        if ($stream.ReadByte() -ne -1) { throw "Wrong length for $name" }
        $parts[$name] = $bytes
      } finally { $stream.Dispose() }
    }
  } finally { $reader.Dispose() }

  $record = $encoding.GetString($parts[$names[1]]) | ConvertFrom-Json
  if ((Get-ContentDigest $parts['demo.html']) -cne $record.html_sha256) { throw 'Invalid HTML digest' }
  # Compiler output can vary across systems. Match source, sample, embedded
  # inputs, checks and published dependency rather than comparing native paths.
  foreach ($key in 'name','dependency','release_commit','verified_files','source_sha256','input_sha256','example_sha256','checks') {
    if (($record.$key | ConvertTo-Json -Compress) -cne ($local.$key | ConvertTo-Json -Compress)) {
      throw "Archive has stale $key. Rebuild and run archive.ps1 -Create."
    }
  }
  $page = $encoding.GetString($parts['demo.html'])
  $start = '<script id="archive" type="application/json">'
  $begin = $page.IndexOf($start, [StringComparison]::Ordinal)
  if ($begin -lt 0) { throw 'Missing inputs' }
  $begin += $start.Length
  $end = $page.IndexOf('</script>', $begin, [StringComparison]::Ordinal)
  $data = $page.Substring($begin, $end - $begin)
  if ((Get-ContentDigest $encoding.GetBytes($data)) -cne $record.input_sha256) { throw 'Input mismatch' }
  $start = "const exports = {};`n"
  $begin = $page.IndexOf($start, [StringComparison]::Ordinal)
  if ($begin -lt 0) { throw 'Missing engine' }
  $begin += $start.Length
  $end = $page.IndexOf("`nreturn Object.freeze(exports);", $begin, [StringComparison]::Ordinal)
  $engine = $page.Substring($begin, $end - $begin)
  if ((Get-ContentDigest $encoding.GetBytes($engine)) -cne $record.engine_sha256) { throw 'Engine mismatch' }
  if ($Create) { [IO.File]::WriteAllBytes($target, $buffer.ToArray()) }
  Write-Output "Verified docs/demo.zip  $($record.dependency)  $(Get-ContentDigest $buffer.ToArray())"
} finally { $buffer.Dispose() }
