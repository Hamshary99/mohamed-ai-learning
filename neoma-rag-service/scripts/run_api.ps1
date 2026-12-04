param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$env:PYTHONPATH = "$ProjectRoot\src"

Write-Host ""
Write-Host "Starting NEOMA RAG FastAPI service..." -ForegroundColor Cyan
Write-Host "  Test Playground (with FAQ box): http://${BindHost}:${Port}/" -ForegroundColor Green
Write-Host "  Swagger OpenAPI Docs:           http://${BindHost}:${Port}/docs" -ForegroundColor Green
Write-Host "  Health Endpoint:                http://${BindHost}:${Port}/health" -ForegroundColor Green
Write-Host "  Daily Token Metrics:            http://${BindHost}:${Port}/metrics/daily" -ForegroundColor Green
Write-Host ""

& ".\.venv\Scripts\uvicorn.exe" api.main:app --host $BindHost --port $Port --reload
