$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$files=Get-ChildItem -Path (Join-Path $root 'reportes'),(Join-Path $root 'feedback_empresas') -Recurse -Filter '*.docx' -File | Where-Object { !$_.Name.StartsWith('~$') }
$word=New-Object -ComObject Word.Application
try {
    $word.Visible=$false
    $word.DisplayAlerts=0
    foreach ($file in $files) {
        $doc=$word.Documents.Open($file.FullName,$false,$true)
        try {
            $pdf=[IO.Path]::ChangeExtension($file.FullName,'.pdf')
            $doc.ExportAsFixedFormat($pdf,17)
            Write-Output $file.Name
        } finally { $doc.Close(0) }
    }
} finally { $word.Quit() }
