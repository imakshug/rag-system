# Runs the whole app locally for free: the API on :8080 and the web page on :5173,
# each in its own window (close the window or press Ctrl+C there to stop it).
# Uses .env as usual (OpenRouter key, Neon dev DATABASE_URL). Run: .\scripts\dev.ps1
$root = Split-Path $PSScriptRoot -Parent

# Real environment variables override .env, so this only adds the local web origin.
Start-Process powershell -WorkingDirectory $root -ArgumentList '-NoExit', '-Command',
    "`$env:ALLOWED_ORIGINS = 'http://localhost:5173'; uv run uvicorn api.main:create_app --factory --port 8080"

Start-Process powershell -WorkingDirectory "$root\web" -ArgumentList '-NoExit', '-Command',
    "`$env:VITE_API_URL = 'http://localhost:8080'; if (-not (Test-Path node_modules)) { npm ci }; npm run dev"

# The page shows a warm-up state until the API has loaded its models (about 1-2 minutes).
Start-Sleep -Seconds 5
Start-Process 'http://localhost:5173'
