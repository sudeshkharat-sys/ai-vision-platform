@echo off
setlocal EnableDelayedExpansion
:: ============================================================================
::  update.bat - update an EXISTING AIVision install IN PLACE, keeping its data.
::
::  Usage:   update.bat "E:\AIVision-App\AIVision"
::           (the folder that holds aivision.exe, data, logs and aivision.cfg)
::
::  What it does:
::    1. builds the new version into a temporary folder (never into your install)
::    2. backs up the current program files (NOT the data) next to your install
::    3. replaces ONLY aivision.exe and the _internal folder in your install
::    Your data folder, logs and aivision.cfg are never touched.
:: ============================================================================

if "%~1"=="" goto usage
set "TARGET=%~f1"
if not exist "%TARGET%\aivision.exe" goto no_exe

:: AIVision must be closed
tasklist /FI "IMAGENAME eq aivision.exe" 2>nul | find /I "aivision.exe" >nul
if not errorlevel 1 goto still_running

for %%I in ("%TARGET%") do set "DRIVE=%%~dI"
set "TEMP_OUT=%DRIVE%\AIVision-update-build"
set "BACKUP=%DRIVE%\AIVision-program-backup"

:: the temporary build folder must never hold data
if exist "%TEMP_OUT%\AIVision\data" goto temp_has_data
if exist "%TEMP_OUT%" rmdir /s /q "%TEMP_OUT%"

echo.
echo [update 1/3] %time% - Building the new version into %TEMP_OUT% ...
set "AIV_OUT=%TEMP_OUT%"
call "%~dp0build.bat"
if errorlevel 1 goto build_failed
if not exist "%TEMP_OUT%\AIVision\aivision.exe" goto build_failed

echo.
echo [update 2/3] %time% - Backing up the current program files to %BACKUP% (data is not copied) ...
robocopy "%TARGET%\_internal" "%BACKUP%\_internal" /MIR /R:1 /W:1 /NFL /NDL /NJH /NJS >nul
if errorlevel 8 goto backup_failed
copy /Y "%TARGET%\aivision.exe" "%BACKUP%\aivision.exe" >nul

echo.
echo [update 3/3] %time% - Replacing the program files in %TARGET% ...
robocopy "%TEMP_OUT%\AIVision\_internal" "%TARGET%\_internal" /MIR /R:1 /W:1 /NFL /NDL /NJH /NJS >nul
if errorlevel 8 goto copy_failed
copy /Y "%TEMP_OUT%\AIVision\aivision.exe" "%TARGET%\aivision.exe" >nul
if errorlevel 1 goto copy_failed

echo.
echo ============================================================
echo  UPDATE COMPLETE at %time%
echo  Updated : %TARGET%
echo  Data    : untouched
echo  Backup of the old program files: %BACKUP%
echo  Start it with:  cd "%TARGET%"  then  aivision.exe
echo ============================================================
endlocal
exit /b 0

:usage
echo Usage: update.bat "E:\AIVision-App\AIVision"
exit /b 1
:no_exe
echo [ERROR] "%TARGET%\aivision.exe" not found. Give the folder that holds aivision.exe.
exit /b 1
:still_running
echo [ERROR] AIVision is still running. Close it (Ctrl+C in its window) and try again.
exit /b 1
:temp_has_data
echo [ERROR] %TEMP_OUT%\AIVision\data exists - refusing to delete it. Move it away and try again.
exit /b 1
:build_failed
echo [ERROR] The build failed, so NOTHING was changed in %TARGET%.
exit /b 1
:backup_failed
echo [ERROR] Could not back up the program files, so NOTHING was changed in %TARGET%.
exit /b 1
:copy_failed
echo [ERROR] Copying the new program files failed. Your data is safe.
echo         Put the old program files back from %BACKUP% (the _internal folder and aivision.exe).
exit /b 1
