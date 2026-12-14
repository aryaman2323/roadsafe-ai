# Windows PowerShell 5.1 or PowerShell 7
[CmdletBinding()]
param([string]$Destination = (Join-Path $HOME 'Downloads\RoadSafe-data\RDD2022-India'))
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -AssemblyName System.Net.Http
$url = 'https://ndownloader.figshare.com/files/38030910'
$folder = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
$target = Join-Path $folder 'RDD2022_India.zip'
$notice = Join-Path $folder 'RDD2022_India.attribution.txt'

function Test-IndiaArchive([string]$Path) {
    # SHA-256 pinned after verifying the member against Figshare ZIP CRC32 F186F6F8.
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne "28EAB0AA85638855E1907E63B175BE2305A0ACCD018C54603037D3FB8CAB963A") { throw "File differs from the verified Figshare v1 India archive: $Path" }
    $zip = [IO.Compression.ZipFile]::OpenRead($Path)
    try {
        $photos = 0
        $labels = 0
        foreach ($entry in $zip.Entries) {
            if ($entry.Name -match '^India_.*\.jpg$') { $photos++ }
            if ($entry.Name -match '^India_.*\.xml$') { $labels++ }
        }
        if (!$photos -or !$labels) { throw "Missing India images or XML annotations in $Path" }
        Write-Host "$photos India JPG files and $labels XML files found."
    } finally { $zip.Dispose() }
}

[IO.Directory]::CreateDirectory($folder) | Out-Null
if ([IO.File]::Exists($target)) {
    Test-IndiaArchive $target
    Write-Host 'Reusing existing archive. No network request made.'
} else {
    $temp = "$target.$([guid]::NewGuid()).part"
    $handler = [Net.Http.HttpClientHandler]::new()
    $handler.AllowAutoRedirect = $true
    # Stored India.zip member of the immutable Figshare v1 ZIP (local header + 47 bytes).
    $handler.MaxAutomaticRedirections = 5
    $handler.UseDefaultCredentials = $false
    $client = [Net.Http.HttpClient]::new($handler)
    $client.DefaultRequestHeaders.Range = [Net.Http.Headers.RangeHeaderValue]::new(609341079,1136050223)
    $client.Timeout = [TimeSpan]::FromMinutes(60)
    $response = $null
    try {
        Write-Host "Downloading public India archive from $url"
        $response = $client.GetAsync($url, [Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
        if ([int]$response.StatusCode -ne 206 -or [string]$response.Content.Headers.ContentRange -ne "bytes 609341079-1136050223/13264172619") {
            throw "Public download returned HTTP $([int]$response.StatusCode). Expected the exact public India byte range."
        }
        $file = [IO.File]::Open($temp, [IO.FileMode]::CreateNew)
        try {
            $response.Content.CopyToAsync($file).GetAwaiter().GetResult() | Out-Null
            $expected = $response.Content.Headers.ContentLength
            if ($file.Length -ne 526709145) { throw 'Incomplete download.' }
        } finally { $file.Dispose() }
        Test-IndiaArchive $temp
        [IO.File]::Move($temp, $target)
    } finally {
        if ($response) { $response.Dispose() }
        $client.Dispose()
        if ([IO.File]::Exists($temp)) { [IO.File]::Delete($temp) }
    }
}
$hash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash
@"
RDD2022 India subset, CRDDC 2022
Deeksha Arya, Hiroya Maeda, Yoshihide Sekimoto, Hiroshi Omata, Sanjay Kumar Ghosh, Durga Toshniwal, Madhavendra Sharma, Van Vung Pham, Jingtao Zhong, Muneer Al-Hammadi, Mamoona Birkhez Shami, Du Nguyen, Hanglin Cheng, Jing Zhang, Alex Klein-Paste, Helge Mork, Frank Lindseth, Toshikazu Seto, Alexander Mraz, Takehiro Kashiyama
Dataset record: https://doi.org/10.6084/m9.figshare.21431547.v1
Publisher links: https://github.com/sekilab/RoadDamageDetector
Public source (RDD2022/India.zip inside archive): $url
CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
Retain attribution and licence notices, indicate any changes when sharing. Preserve original notices.
The downloader does not modify archive contents.
Local SHA-256 (not a publisher checksum): $hash
"@ | Set-Content -LiteralPath $notice -Encoding UTF8
Write-Host "Archive: $target"
Write-Host "Attribution: $notice"



