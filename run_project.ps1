<#
.SYNOPSIS
  Starts the AETHER Unified Backend (port 8000) and Forest Monitoring Frontend (port 5173).
#>

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting AETHER Unified FastAPI Backend on http://localhost:8000 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; python -m uvicorn main:app --host 0.0.0.0 --port 8000 --app-dir 'Forest-management\backend'"

Write-Host "Starting Forest Monitoring Vite Frontend on http://localhost:5173 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; npm run dev --prefix 'Forest Monitoring' -- --host"
