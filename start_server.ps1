# PowerShell script to start a simple HTTP server for SmartScholars
# This uses Python's built-in HTTP server

$PORT = 8000
$HOST = "localhost"
$URL = "http://$HOST`:$PORT/index.html"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "🎓 SmartScholars Local Server" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Starting server on: $URL" -ForegroundColor Yellow
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Red
Write-Host "============================================================" -ForegroundColor Cyan

# Try to start Python HTTP server
try {
    # Check if Python is available
    $pythonVersion = python --version 2>$null
    if ($pythonVersion) {
        Write-Host "✅ Python found: $pythonVersion" -ForegroundColor Green
        Write-Host "🚀 Starting Python HTTP server..." -ForegroundColor Yellow
        
        # Open browser
        Start-Process $URL
        Write-Host "🌐 Browser opened automatically" -ForegroundColor Green
        
        # Start server
        python -m http.server $PORT
    } else {
        throw "Python not found"
    }
} catch {
    Write-Host "⚠️  Python not available. Using alternative method..." -ForegroundColor Yellow
    
    # Alternative: Just open the HTML file directly
    Write-Host "📂 Opening HTML file directly in browser..." -ForegroundColor Yellow
    Start-Process "index.html"
    Write-Host "✅ SmartScholars opened in default browser" -ForegroundColor Green
    Write-Host "Note: File opened directly (not via HTTP server)" -ForegroundColor Yellow
}