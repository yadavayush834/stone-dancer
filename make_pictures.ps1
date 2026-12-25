# Makes training pictures in small batches, several Blenders side by side.
# Run it again to continue after an interruption; finished pictures are kept.
param([int]$Count = 6000, [int]$Batch = 200, [int]$Workers = 2, [string]$Out = "output/pictures2")
Set-Location $PSScriptRoot
$blender = (Get-ChildItem "$env:ProgramFiles\Blender Foundation\*\blender.exe" | Select-Object -Last 1).FullName
New-Item -ItemType Directory -Force "$Out/logs" | Out-Null
$started = Get-Date
$todo = [System.Collections.Queue]::new()
for ($seed = 0; $seed -lt $Count; $seed += $Batch) { $todo.Enqueue($seed) }
$running = @()
while ($todo.Count -or $running) {
    while ($todo.Count -and $running.Count -lt $Workers) {
        $seed = $todo.Dequeue()
        $size = [math]::Min($Batch, $Count - $seed)
        $p = Start-Process $blender -ArgumentList "-b --factory-startup -t 6 --python-exit-code 1 --python blender/make_pictures.py -- --count $size --seed $seed --out $Out" -PassThru -WindowStyle Hidden -RedirectStandardOutput "$Out/logs/$seed.log" -RedirectStandardError "$Out/logs/$seed.err"
        $null = $p.Handle; $p.PriorityClass = 'BelowNormal'
        $running += [pscustomobject]@{ Seed = $seed; Process = $p }
    }
    Start-Sleep 1
    foreach ($job in @($running | Where-Object { $_.Process.HasExited })) {
        if ($job.Process.ExitCode -ne 0) {
            "batch at $($job.Seed) failed with exit $($job.Process.ExitCode)"; Get-Content "$Out/logs/$($job.Seed).err" -Tail 5
            $running | Where-Object { -not $_.Process.HasExited } | ForEach-Object { $_.Process | Wait-Process }
            exit 1
        }
        $running = @($running | Where-Object { $_ -ne $job })
        "{0}/{1} after {2:N0}s" -f @(Get-ChildItem $Out -Filter *.json).Count, $Count, ((Get-Date) - $started).TotalSeconds
    }
}
