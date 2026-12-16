$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$remote='AI4PsychologyFinalProject-Part3'
ssh psych-gpu "mkdir -p ~/$remote"
if ($LASTEXITCODE -ne 0) {throw 'SSH failed'}
scp -r part3 scripts tests examples docs requirements.txt README.md "psych-gpu:$remote/"
if ($LASTEXITCODE -ne 0) {throw 'Code upload failed'}
Write-Host 'Only code, demo materials and templates uploaded. No private recordings or votes.'
