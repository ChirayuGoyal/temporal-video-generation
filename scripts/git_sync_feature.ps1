# Git init, commit, push to Azure DevOps feature branch
$ErrorActionPreference = "Stop"
Set-Location "c:\projects\Temporal_Video_Generation"

if (-not (Test-Path .git)) {
  git init
}

$remote = "https://EnterpriseServiceDelivery@dev.azure.com/EnterpriseServiceDelivery/PeopleFirst_GenAI/_git/temporal-video-gen"
$existing = git remote 2>$null
if ($existing -match "origin") {
  git remote set-url origin $remote
} else {
  git remote add origin $remote
}

git checkout -B feature/agentic-video-pipeline
git add -A
git status

# Commit (may fail if user.email not set — surface that clearly)
git commit -m "Initial UVG agentic temporal video generation pipeline"
if ($LASTEXITCODE -ne 0) {
  Write-Output "COMMIT_FAILED exit=$LASTEXITCODE"
  exit $LASTEXITCODE
}

git rev-parse HEAD
git push -u origin HEAD
if ($LASTEXITCODE -ne 0) {
  Write-Output "PUSH_FAILED exit=$LASTEXITCODE"
  exit $LASTEXITCODE
}

Write-Output "SUCCESS"
git remote -v
git status -sb
