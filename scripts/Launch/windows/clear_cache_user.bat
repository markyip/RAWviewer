@echo off
setlocal EnableExtensions EnableDelayedExpansion
REM End-user cache wipe (copied next to RAWviewer.exe on Windows install).
REM Removes: thumbnails, search index and models in %%USERPROFILE%%\.rawviewer_cache,
REM logs, HKCU\Software\RAWviewer.
REM Keeps: the app, photos, XMP sidecars, looks, presets, names given to people
REM and the export signature picture.

echo.
echo ========================================
echo  RAWviewer - clear cache and session
echo ========================================
echo.
echo This removes thumbnails, the search index, downloaded search models
echo (they download again when needed) and app preferences.
echo Your photos, XMP sidecars, looks, presets and people names are kept.
echo.

echo Closing RAWviewer if running...
taskkill /F /IM RAWviewer.exe /T >nul 2>&1
timeout /t 2 /nobreak >nul

set "CLEARED=0"
set "FAILED=0"

call :ClearPhotoCache "%USERPROFILE%\.rawviewer_cache"
call :RemoveTree "%LOCALAPPDATA%\RAWviewer\logs" "runtime logs"
call :RemoveTree "%APPDATA%\RAWviewer\logs" "roaming logs"
call :RemoveTree "%LOCALAPPDATA%\RAWviewer\cache" "install cache folder"
call :RemoveTree "%LOCALAPPDATA%\RAWviewer\CrashDumps" "crash dumps"

echo Clearing QSettings / session registry...
reg query "HKCU\Software\RAWviewer" >nul 2>&1
if !ERRORLEVEL! EQU 0 (
    reg delete "HKCU\Software\RAWviewer" /f >nul 2>&1
    if !ERRORLEVEL! EQU 0 (
        set "CLEARED=1"
        echo   Removed HKCU\Software\RAWviewer
    ) else (
        echo   WARNING: Could not remove registry key HKCU\Software\RAWviewer
        set "FAILED=1"
    )
) else (
    echo   Registry already clean
)

echo.
if !FAILED! NEQ 0 (
    echo Finished with warnings - close RAWviewer fully and run again if needed.
    pause
    exit /b 1
)
if "!CLEARED!"=="0" (
    echo Nothing to clear - cache was already clean.
) else (
    echo Done. Reopen RAWviewer and your folder; the first open may rebuild cache.
)
pause
exit /b 0

REM The cache folder also holds names given to people and the signature picture.
:ClearPhotoCache
if not exist "%~1\" exit /b 0
echo Removing thumbnails, search index and downloaded search models:
echo   %~1
for /d %%D in ("%~1\*") do rmdir /s /q "%%~fD" >nul 2>&1
for %%F in ("%~1\*") do call :DeleteCacheFile "%%~fF"
set "CLEARED=1"
for /d %%D in ("%~1\*") do (
    echo   WARNING: Could not fully remove %%~nxD - file may be locked.
    set "FAILED=1"
)
exit /b 0

:DeleteCacheFile
set "FILE_NAME=%~nx1"
if /I "%FILE_NAME%"=="export_signature.png" exit /b 0
if /I "%FILE_NAME:~0,23%"=="people_clusters.sqlite3" exit /b 0
del /f /q "%~1" >nul 2>&1
if exist "%~1" (
    echo   WARNING: Could not remove %FILE_NAME% - file may be locked.
    set "FAILED=1"
)
exit /b 0

:RemoveTree
set "TARGET=%~1"
set "LABEL=%~2"
if not exist "%TARGET%" exit /b 0
echo Removing %LABEL%:
echo   %TARGET%
rmdir /s /q "%TARGET%" >nul 2>&1
if exist "%TARGET%" (
    echo   WARNING: Could not fully remove - file may be locked.
    set "FAILED=1"
) else (
    set "CLEARED=1"
)
exit /b 0
