@echo off
setlocal
cd /d "%~dp0"
where docker.exe >nul 2>&1
if errorlevel 1 goto install

docker info --format "{{.OSType}}" >nul 2>&1
if errorlevel 1 docker desktop start --timeout 120
if errorlevel 1 goto install

if not defined ALPHA_GARDEN_PORT set "ALPHA_GARDEN_PORT=8787"
docker compose --env-file .env.example up --build --wait --wait-timeout 120
if errorlevel 1 goto failed

echo Alpha Garden is ready at http://127.0.0.1:%ALPHA_GARDEN_PORT%/
if /i not "%~1"=="--no-browser" start "" "http://127.0.0.1:%ALPHA_GARDEN_PORT%/"
exit /b 0

:install
echo Install or start Docker Desktop in Linux containers mode, then retry.
goto end

:failed
echo Start failed. Check Docker Desktop and the port. For logs, run docker compose logs web.
:end
pause
exit /b 1
