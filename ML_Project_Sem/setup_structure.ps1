# Creates the empty folder structure (Windows PowerShell)
$root = "ML_Project_GroupXX"
$dirs = @("data","notebooks","src","outputs\logs","outputs\figures","outputs\results","paper","report\figures_used_in_report")
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path "$root\$d" | Out-Null }
$files = @("README.md","requirements.txt","config.yaml","data\README.md","outputs\README.md","paper\README.md","report\README.md","src\README.md","notebooks\README.md")
foreach ($f in $files) { New-Item -ItemType File -Force -Path "$root\$f" | Out-Null }
Write-Host "Done: $root created"
