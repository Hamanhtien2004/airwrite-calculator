$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$ppt = New-Object -ComObject PowerPoint.Application
try {
    foreach ($name in @('AirWrite_Gioi_Thieu_San_Pham','AirWrite_Cong_Nghe_Thuat_Toan')) {
        $file = Join-Path $PSScriptRoot ($name + '.pptx')
        $renderPath = Join-Path $PSScriptRoot ('.build\render\' + $name)
        New-Item -ItemType Directory -Force -Path $renderPath | Out-Null
        $deck = $ppt.Presentations.Open($file, $true, $false, $false)
        $deck.Export($renderPath, 'PNG', 1600, 900)
        Write-Output "$name : $($deck.Slides.Count) slides rendered"
        $deck.Close()
        [System.Runtime.InteropServices.Marshal]::ReleaseComObject($deck) | Out-Null
    }
} finally {
    $ppt.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null
}
