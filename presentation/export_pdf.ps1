param(
    [Parameter(Mandatory=$true)][string]$InputPptx,
    [Parameter(Mandatory=$true)][string]$OutputPdf,
    [string]$RenderDirectory = ''
)
$ErrorActionPreference = 'Stop'
$inputFile = (Resolve-Path -LiteralPath $InputPptx).Path
$outputFile = [IO.Path]::GetFullPath($OutputPdf)
[IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($outputFile)) | Out-Null
$alreadyRunning = @(Get-Process POWERPNT -ErrorAction SilentlyContinue).Count -gt 0
$powerPoint = $null
$document = $null
try {
    # File-conversion API; no window, macros, slide edits or user interaction.
    $powerPoint = New-Object -ComObject PowerPoint.Application
    $document = $powerPoint.Presentations.Open($inputFile, -1, 0, 0)
    $document.SaveAs($outputFile, 32) # ppSaveAsPDF: native text/vector PDF
    if ($RenderDirectory) {
        $renderPath = [IO.Path]::GetFullPath($RenderDirectory)
        [IO.Directory]::CreateDirectory($renderPath) | Out-Null
        $document.Export($renderPath, 'PNG', 1600, 900)
    }
    Write-Output "PowerPoint exported $($document.Slides.Count) slides to $outputFile"
} finally {
    if ($document) {
        $document.Close()
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($document)
    }
    if ($powerPoint) {
        if (-not $alreadyRunning) { $powerPoint.Quit() }
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint)
    }
}
if (-not (Test-Path -LiteralPath $outputFile)) { throw 'PowerPoint did not create the PDF.' }
