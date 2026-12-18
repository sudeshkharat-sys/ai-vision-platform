@echo off
setlocal EnableDelayedExpansion

echo ============================================================
echo  AI Vision Platform - Windows EXE Build Script
echo ============================================================

:: Resolve repo root (two levels up from deploy\exe)
set "DEPLOY_DIR=%~dp0"
pushd "%~dp0..\.."
set "REPO_ROOT=%CD%"
popd

echo [DEBUG] DEPLOY_DIR = %DEPLOY_DIR%
echo [DEBUG] REPO_ROOT  = %REPO_ROOT%

:: --------------------------------------------------------------------------
:: Step 1 - Check Python
:: --------------------------------------------------------------------------
echo.
echo [1/6] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.11 from https://www.python.org/downloads/
    exit /b 1
)
python --version

:: --------------------------------------------------------------------------
:: Step 2 - Check Node
:: --------------------------------------------------------------------------
echo.
echo [2/6] Checking Node.js / npm...
node --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js not found. Install from https://nodejs.org/
    exit /b 1
)
node --version
call npm --version

:: --------------------------------------------------------------------------
:: Step 3 - Build React frontend
:: --------------------------------------------------------------------------
echo.
echo [3/6] Building React frontend...
cd /d "%REPO_ROOT%\frontend"

if not exist node_modules (
    echo      Installing npm packages...
    call npm install --legacy-peer-deps
    if errorlevel 1 ( echo [ERROR] npm install failed. & exit /b 1 )
)

set REACT_APP_API_URL=http://localhost:8005/api/v1
set REACT_APP_BASE_URL=http://localhost:8005
:: Build label shown bottom-right in the app: git commit + build time
for /f %%i in ('git rev-parse --short HEAD 2^>nul') do set "GIT_SHORT=%%i"
if not defined GIT_SHORT set "GIT_SHORT=unknown"
set "REACT_APP_BUILD_ID=%GIT_SHORT% %date% %time:~0,5%"
call npm run build
if errorlevel 1 ( echo [ERROR] React build failed. & exit /b 1 )
echo      Frontend built successfully.

:: --------------------------------------------------------------------------
:: Step 4 - Install Python build dependencies
:: --------------------------------------------------------------------------
echo.
echo [4/6] Installing Python build dependencies...
cd /d "%REPO_ROOT%"
pip install pyinstaller ^
    fastapi uvicorn[standard] sqlalchemy[asyncio] asyncpg psycopg2-binary ^
    celery[redis] redis transformers sentencepiece protobuf ultralytics ^
    Pillow supervision opencv-python-headless pyyaml python-dotenv ^
    pydantic pydantic-settings passlib[bcrypt] python-jose[cryptography] ^
    python-multipart websockets loguru
if errorlevel 1 ( echo [ERROR] pip install failed. & exit /b 1 )

:: Refuse to build an exe whose PyTorch has no GPU support (it would train on the CPU, very slow)
echo      Checking PyTorch in this Python...
python -c "import sys,torch; print('     ', sys.executable); print('      torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
    if not defined AIV_ALLOW_CPU (
        echo [ERROR] This Python's PyTorch cannot use the GPU, so the exe would be CPU-only.
        echo         Run the build from the conda env that prints "True" ^(conda activate ai-vision^),
        echo         or set AIV_ALLOW_CPU=1 to build a CPU-only exe on purpose.
        exit /b 1
    )
)

:: --------------------------------------------------------------------------
:: Step 5 - Check for portable binaries
:: --------------------------------------------------------------------------
echo.
echo [5/6] Checking portable service binaries...

:: Always cd back to DEPLOY_DIR before file checks so relative logic is correct
cd /d "%DEPLOY_DIR%"

if exist "resources\postgres\bin\pg_ctl.exe" (
    echo      PostgreSQL binaries found.
) else (
    echo.
    echo [WARNING] Portable PostgreSQL NOT found.
    echo          Expected: %DEPLOY_DIR%resources\postgres\bin\pg_ctl.exe
    echo.
    echo   Download the binary ZIP from:
    echo   https://www.enterprisedb.com/download-postgresql-binaries
    echo   Extract bin\ lib\ share\ into: deploy\exe\resources\postgres\
    echo.
    set /p CONTINUE="Continue build without PostgreSQL binaries? [y/N]: "
    if /i "!CONTINUE!" neq "y" exit /b 1
)

if exist "resources\redis\redis-server.exe" (
    echo      Redis binary found.
) else (
    echo.
    echo [WARNING] Portable Redis NOT found.
    echo          Expected: %DEPLOY_DIR%resources\redis\redis-server.exe
    echo.
    echo   Download from: https://github.com/microsoftarchive/redis/releases
    echo   Place redis-server.exe and redis-cli.exe in: deploy\exe\resources\redis\
    echo.
    set /p CONTINUE="Continue build without Redis binary? [y/N]: "
    if /i "!CONTINUE!" neq "y" exit /b 1
)

:: --------------------------------------------------------------------------
:: Step 6 - Run PyInstaller
:: --------------------------------------------------------------------------
echo.
echo [6/6] Running PyInstaller...
cd /d "%DEPLOY_DIR%"

:: Pick a build/output drive that keeps this build away from an existing
:: install: prefer E:\ (fresh test drive) and only fall back to D:\ if
:: E:\ isn't available. This avoids clobbering an old exe living on D:\.
if exist "E:\" (
    set "BUILD_DRIVE=E:"
) else (
    set "BUILD_DRIVE=D:"
)
echo      Using build drive: %BUILD_DRIVE%

:: Build on a non-C: drive to avoid C: space issues and Defender file locks.
:: Output goes straight to <drive>\AIVision-App — no xcopy needed.
set "PYI_TEMP=%BUILD_DRIVE%\aivision-build-temp"
set "PYI_WORK=%PYI_TEMP%\work"
set "PYI_DIST=%BUILD_DRIVE%\AIVision-App"

:: Optional: build somewhere else with   set AIV_OUT=E:\AIVision-App-v2   (PowerShell: $env:AIV_OUT="E:\AIVision-App-v2")
if defined AIV_OUT set "PYI_DIST=%AIV_OUT%"

:: SAFETY: PyInstaller empties its output folder first. If a previous build
:: already holds your data there, a new build would DELETE all projects.
if exist "%PYI_DIST%\AIVision\data" (
    echo.
    echo [STOP] %PYI_DIST%\AIVision\data already exists - building here would DELETE it.
    echo        Either build to a NEW folder:   set AIV_OUT=E:\AIVision-App-v2
    echo        or move/copy that data folder somewhere safe first, then build again.
    exit /b 1
)

echo      PyInstaller temp : %PYI_WORK%
echo      Final output     : %PYI_DIST%\AIVision\aivision.exe

:: PyInstaller sometimes ends with exit code -1 (a crash while Python shuts down, or
:: low memory). Its output goes to a LOG FILE (this is how the build that worked
:: before was run). A build counts as good if the exit code is 0, OR the log shows
:: that the final COLLECT step completed. Up to 3 tries.
set "PYI_LOG=%PYI_TEMP%\pyinstaller_build.log"
if not exist "%PYI_TEMP%" mkdir "%PYI_TEMP%"
echo      PyInstaller log  : %PYI_LOG%
echo      This takes 10-20 minutes. The window stays quiet while it works.
echo      To watch progress, in another PowerShell window run:
echo        Get-Content "%PYI_LOG%" -Wait -Tail 5
set "PYI_TRY=0"
:pyi_run
set /a PYI_TRY+=1
echo      PyInstaller try %PYI_TRY% of 3 - started at %time%
python -m PyInstaller launcher.spec --noconfirm --workpath "%PYI_WORK%" --distpath "%PYI_DIST%" > "%PYI_LOG%" 2>&1
set "PYI_RC=%errorlevel%"
if "%PYI_RC%"=="0" goto pyi_done
findstr /C:"Building COLLECT COLLECT-00.toc completed successfully" "%PYI_LOG%" >nul 2>&1
if not errorlevel 1 goto pyi_done_with_code
echo [WARN] PyInstaller failed with code %PYI_RC% on try %PYI_TRY% of 3. Last lines of the log:
powershell -NoProfile -Command "Get-Content -Tail 12 -LiteralPath '%PYI_LOG%'"
if %PYI_TRY% lss 3 goto pyi_run
echo [ERROR] PyInstaller failed with code %PYI_RC% after 3 tries. Full log: %PYI_LOG%
echo         Close other programs, restart the PC and try again.
exit /b 1
:pyi_done_with_code
echo [WARN] PyInstaller returned code %PYI_RC% but its log says the build completed - continuing.
:pyi_done
echo      PyInstaller finished at %time%
if not exist "%PYI_DIST%\AIVision\aivision.exe" ( echo [ERROR] PyInstaller finished but %PYI_DIST%\AIVision\aivision.exe was not created. & exit /b 1 )

:: --------------------------------------------------------------------------
:: Done
:: --------------------------------------------------------------------------
echo.
echo ============================================================
echo  BUILD COMPLETE
echo  Output: %PYI_DIST%\AIVision\aivision.exe
echo ============================================================
echo.
echo To run:
echo   cd %PYI_DIST%\AIVision
echo   aivision.exe
echo.
echo On first launch, the app will:
echo   - Initialize the PostgreSQL database
echo   - Start all services
echo   - Open your browser at http://localhost:8005

endlocal
