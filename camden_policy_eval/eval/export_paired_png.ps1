# Export every chart in results/paired_dot_plots.xlsx as a PNG, through a private Excel instance.
$results = Join-Path (Split-Path $PSScriptRoot -Parent) 'results'
$excel = New-Object -ComObject Excel.Application
try {
    $excel.Visible = $false; $excel.DisplayAlerts = $false
    $book = $excel.Workbooks.Open((Join-Path $results 'paired_dot_plots.xlsx'), 0, $true)
    $excel.CalculateFull()
    foreach ($sheet in $book.Worksheets) {
        $sheet.Activate()
        $n = 0
        foreach ($object in $sheet.ChartObjects()) {
            $n++
            $object.Activate() | Out-Null
            $name = 'paired_' + ($sheet.Name.ToLower() -replace ' ', '_') + $(if ($sheet.Name -eq 'Summary') { @('', '_gain', '_power')[$n] })
            [void]$object.Chart.Export((Join-Path $results "figures\$name.png"))
        }
        $errors = 0
        foreach ($cell in $sheet.UsedRange.Cells) { if ($cell.Text -like '#*') { $errors++ } }
        "$($sheet.Name): $n charts, $errors error cells, A1 = $($sheet.Range('A1').Text), row 5 = $($sheet.Range('B5').Text) $($sheet.Range('C5').Text) $($sheet.Range('D5').Text)"
    }
    $book.Close($false)
} finally {
    $excel.Quit()
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($excel)
}
