# Pull the images built by the retrain workflow and restart both services.
# The drift service must be updated too: it carries the new model's reference data.
# Usage: .\deploy.ps1 -Owner <your-github-username>
param([Parameter(Mandatory = $true)][string]$Owner)
$registry = "ghcr.io/$($Owner.ToLower())"
$env:API_IMAGE = "$registry/diabetes-api:latest"
$env:DRIFT_IMAGE = "$registry/drift-service:latest"
docker compose pull api drift-service
docker compose up -d api drift-service
Write-Host "Running $env:API_IMAGE and $env:DRIFT_IMAGE"
