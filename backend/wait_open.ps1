# Waits until the server answers, shows how long it has been loading, then opens the website.
$url = 'http://127.0.0.1:8000'
$start = Get-Date
for ($i = 0; $i -lt 1800; $i++) {
  try {
    Invoke-WebRequest -UseBasicParsing "$url/health" -TimeoutSec 2 | Out-Null
    Write-Host ""
    Write-Host "READY - opening the website..."
    Start-Process $url
    break
  } catch {
    $s = [int]((Get-Date) - $start).TotalSeconds
    Write-Host -NoNewline ("`rLoading the models... " + $s + " s (usually 1 to 2 minutes)   ")
    Start-Sleep -Seconds 1
  }
}
