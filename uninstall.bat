@echo off
:: RAWviewer Uninstaller v1.5
::
::   uninstall.bat          asks first, then removes RAWviewer
::   uninstall.bat /quiet   no windows; keeps your looks, presets and settings
::
:: Only files RAWviewer put there are deleted. Anything else in the install
:: folder stays. Your photos and their XMP files are never touched.
:: Set RAWVIEWER_UNINSTALL_FULL=1 to delete looks, presets and settings as well.

:: No delayed expansion: it would mangle folder names that contain "!".
setlocal EnableExtensions DisableDelayedExpansion

if /I "%~1"=="__CLEANUP__" goto :CLEANUP

:: ---------------------------------------------------------------- questions
set "BASE_DIR=%~dp0"
if "%BASE_DIR:~-1%"=="\" set "BASE_DIR=%BASE_DIR:~0,-1%"

set "QUIET=0"
if /I "%~1"=="/quiet" set "QUIET=1"
if /I "%~1"=="/S" set "QUIET=1"
set "PERSONAL=0"
if "%RAWVIEWER_UNINSTALL_FULL%"=="1" set "PERSONAL=1"

:: Refuse to run from a source checkout or a folder that is not an install.
set "BAD_FOLDER=0"
if exist "%BASE_DIR%\.git" set "BAD_FOLDER=1"
if not exist "%BASE_DIR%\pixi.toml" if not exist "%BASE_DIR%\RAWviewer.exe" if not exist "%BASE_DIR%\_internal\pixi" set "BAD_FOLDER=1"
if "%BAD_FOLDER%"=="1" (
    echo This folder is not an installed copy of RAWviewer. Nothing was removed.
    if "%QUIET%"=="0" pause
    exit /b 1
)

if "%QUIET%"=="1" goto :HAND_OVER

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Add-Type -AssemblyName System.Windows.Forms;" ^
  "$top = New-Object System.Windows.Forms.Form -Property @{ TopMost = $true };" ^
  "$text = 'Remove RAWviewer from this PC?' + [Environment]::NewLine + [Environment]::NewLine + 'This removes the app, downloaded AI models, thumbnails and the search index. Your photos and their XMP files are not touched.';" ^
  "$r = [System.Windows.Forms.MessageBox]::Show($top, $text, 'Uninstall RAWviewer', 'OKCancel', 'Question');" ^
  "if ($r -eq 'OK') { exit 10 } else { exit 11 }"
if errorlevel 12 goto :ASK_IN_CONSOLE
if errorlevel 11 goto :CANCELLED
if errorlevel 10 goto :ASK_PERSONAL
goto :ASK_IN_CONSOLE

:ASK_PERSONAL
if "%PERSONAL%"=="1" goto :HAND_OVER
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Add-Type -AssemblyName System.Windows.Forms;" ^
  "$top = New-Object System.Windows.Forms.Form -Property @{ TopMost = $true };" ^
  "$text = 'Also delete your own content?' + [Environment]::NewLine + [Environment]::NewLine + 'Looks and presets you imported or saved, AI models you added, camera profiles, names given to people, your signature picture and your settings. This cannot be undone.' + [Environment]::NewLine + [Environment]::NewLine + 'Choose No to keep them for a later install.';" ^
  "$r = [System.Windows.Forms.MessageBox]::Show($top, $text, 'Uninstall RAWviewer', 'YesNo', 'Warning', 'Button2');" ^
  "if ($r -eq 'Yes') { exit 10 } else { exit 11 }"
if errorlevel 11 goto :HAND_OVER
if errorlevel 10 set "PERSONAL=1"
goto :HAND_OVER

:: PowerShell is blocked on some PCs.
:ASK_IN_CONSOLE
choice /c YN /n /m "Remove RAWviewer from this PC? Your photos are not touched. [Y/N] "
if not "%ERRORLEVEL%"=="1" goto :CANCELLED
if "%PERSONAL%"=="1" goto :HAND_OVER
choice /c YN /n /m "Also delete your looks, presets, own AI models, people names, signature and settings? [Y/N] "
if "%ERRORLEVEL%"=="1" set "PERSONAL=1"

:HAND_OVER
:: Run from a copy, outside the folder that is about to go.
set "TEMP_SCRIPT=%TEMP%\uninstall_rawviewer_%RANDOM%.bat"
copy /y "%~f0" "%TEMP_SCRIPT%" >nul
if errorlevel 1 (
    echo Failed to prepare uninstaller. Nothing was removed.
    if "%QUIET%"=="0" pause
    exit /b 1
)
cd /d "%TEMP%"
start "" /min "%ComSpec%" /c call "%TEMP_SCRIPT%" __CLEANUP__ "%BASE_DIR%" %QUIET% %PERSONAL%
exit /b 0

:CANCELLED
echo Uninstall cancelled. Nothing was removed.
exit /b 0

:: ------------------------------------------------------------------ removal
:CLEANUP
set "TARGET_DIR=%~2"
set "QUIET=%~3"
set "PERSONAL=%~4"
if not defined TARGET_DIR exit /b 1
if exist "%TARGET_DIR%\.git" exit /b 1
cd /d "%TEMP%"

timeout /t 2 /nobreak >nul 2>&1

:: Stop RAWviewer and anything else running out of the install folder. Other
:: Python programs are left alone.
taskkill /F /T /IM RAWviewer.exe >nul 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$root = $env:TARGET_DIR.TrimEnd('\') + '\';" ^
  "Get-Process pixi,python,pythonw,RAWviewer,RAWviewer_Setup,WindowsShareHelper -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($root, [StringComparison]::OrdinalIgnoreCase) } |" ^
  " Stop-Process -Force -ErrorAction SilentlyContinue" >nul 2>&1
timeout /t 1 /nobreak >nul 2>&1

:: Settings - Apps entry
reg delete "HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\RAWviewer" /f >nul 2>&1

:: Open With / Default Programs registration (must track bootstrap._register_file_associations)
reg delete "HKCU\Software\Classes\Applications\RAWviewer.exe" /f >nul 2>&1
reg delete "HKCU\Software\Classes\RAWviewer.Image" /f >nul 2>&1
reg delete "HKCU\Software\RAWviewer\Capabilities" /f >nul 2>&1
reg delete "HKCU\Software\RegisteredApplications" /v RAWviewer /f >nul 2>&1

:: Per-extension OpenWithProgids / OpenWithList / accidental ProgId default
:: Keep in sync with src/raw_file_extensions.get_supported_extensions()
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$progId = 'RAWviewer.Image';" ^
  "$exts = @(" ^
  "  '.cr2','.cr3','.crn','.nef','.nefx','.arw','.dng','.orf','.rw2','.pef','.srw','.x3f','.raf'," ^
  "  '.3fr','.fff','.iiq','.cap','.erf','.mef','.mos','.nrw','.rwl','.srf'," ^
  "  '.jpeg','.jpg','.png','.gif','.webp','.heif','.heic','.hif','.avif','.tif','.tiff'" ^
  ");" ^
  "foreach ($ext in $exts) {" ^
  "  $owp = \"HKCU:\\Software\\Classes\\$ext\\OpenWithProgids\";" ^
  "  if (Test-Path -LiteralPath $owp) { Remove-ItemProperty -LiteralPath $owp -Name $progId -ErrorAction SilentlyContinue };" ^
  "  $extKey = \"HKCU:\\Software\\Classes\\$ext\";" ^
  "  if (Test-Path -LiteralPath $extKey) {" ^
  "    $def = (Get-ItemProperty -LiteralPath $extKey -Name '(default)' -ErrorAction SilentlyContinue).'(default)';" ^
  "    if ($def -eq $progId) { Remove-ItemProperty -LiteralPath $extKey -Name '(default)' -ErrorAction SilentlyContinue }" ^
  "  };" ^
  "  $owl = \"HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\FileExts\\$ext\\OpenWithList\";" ^
  "  if (Test-Path -LiteralPath $owl) {" ^
  "    $props = Get-ItemProperty -LiteralPath $owl;" ^
  "    foreach ($name in @($props.PSObject.Properties.Name)) {" ^
  "      if ($name -in @('PSPath','PSParentPath','PSChildName','PSDrive','PSProvider')) { continue };" ^
  "      if ($props.$name -eq 'RAWviewer.exe') { Remove-ItemProperty -LiteralPath $owl -Name $name -ErrorAction SilentlyContinue }" ^
  "    }" ^
  "  };" ^
  "  $owp2 = \"HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\FileExts\\$ext\\OpenWithProgids\";" ^
  "  if (Test-Path -LiteralPath $owp2) { Remove-ItemProperty -LiteralPath $owp2 -Name $progId -ErrorAction SilentlyContinue }" ^
  "}" >nul 2>&1

:: Refresh shell icons / associations
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Add-Type -Namespace Win32 -Name Native -MemberDefinition '[DllImport(\"shell32.dll\")] public static extern void SHChangeNotify(int e, int f, IntPtr i, IntPtr d);';" ^
  "[Win32.Native]::SHChangeNotify(0x8000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)" >nul 2>&1

:: Shortcuts
if exist "%USERPROFILE%\Desktop\RAWviewer.lnk" del /f /q "%USERPROFILE%\Desktop\RAWviewer.lnk" >nul 2>&1
if defined PUBLIC if exist "%PUBLIC%\Desktop\RAWviewer.lnk" del /f /q "%PUBLIC%\Desktop\RAWviewer.lnk" >nul 2>&1
set "START_MENU_PROG=%APPDATA%\Microsoft\Windows\Start Menu\Programs"
if exist "%START_MENU_PROG%\RAWviewer.lnk" del /f /q "%START_MENU_PROG%\RAWviewer.lnk" >nul 2>&1

:: Install folder: these names only, never the whole folder.
:: Keep in sync with _INSTALLED_ITEMS in src/bootstrap.py (tested).
set "RETRY=0"
:REMOVE_APP
for %%I in (
    ".pixi" ".setup_cache" "ai_cuda" "ai_cuda.part" "_internal" "_launcher"
    "i18n" "icons" "scripts" "src" "wheels"
) do if exist "%TARGET_DIR%\%%~I\" rd /s /q "%TARGET_DIR%\%%~I" >nul 2>&1
for %%I in (
    "RAWviewer.exe" "RAWviewer_Setup.exe" "clear_cache.bat" "create_shortcuts.vbs"
    "launcher.vbs" "pixi.lock" "pixi.toml" "run_with_debug_log.bat"
    "torch_provider.json" "uninstall.bat"
) do if exist "%TARGET_DIR%\%%~I" del /f /q "%TARGET_DIR%\%%~I" >nul 2>&1

:: Downloaded AI models. In a folder that is not named RAWviewer, "models" may
:: be the user's own, so it stays and the last message says so.
for %%D in ("%TARGET_DIR%") do set "TARGET_NAME=%%~nxD"
if /I "%TARGET_NAME%"=="RAWviewer" if exist "%TARGET_DIR%\models\" rd /s /q "%TARGET_DIR%\models" >nul 2>&1

:: Logs and map tiles. They share the default install folder.
for %%I in (logs map_tiles cache CrashDumps models) do if exist "%LOCALAPPDATA%\RAWviewer\%%I\" rd /s /q "%LOCALAPPDATA%\RAWviewer\%%I" >nul 2>&1
if exist "%LOCALAPPDATA%\RAWviewer\enable_debug_log" del /f /q "%LOCALAPPDATA%\RAWviewer\enable_debug_log" >nul 2>&1

set "APP_LEFT=0"
for %%I in (".pixi" "_internal" "_launcher" "src" "RAWviewer.exe") do if exist "%TARGET_DIR%\%%~I" set "APP_LEFT=1"
if "%APP_LEFT%"=="0" goto :APP_GONE
set /a RETRY+=1
if %RETRY% GEQ 10 goto :APP_GONE
timeout /t 2 /nobreak >nul 2>&1
goto :REMOVE_APP

:APP_GONE
:: Without /s: these succeed only when nothing is left inside.
if exist "%TARGET_DIR%\" rd "%TARGET_DIR%" >nul 2>&1
if exist "%LOCALAPPDATA%\RAWviewer\" rd "%LOCALAPPDATA%\RAWviewer" >nul 2>&1

:: Thumbnails, search index and downloaded models; names given to people and the
:: signature picture live in the same folder.
set "CACHE_DIR=%USERPROFILE%\.rawviewer_cache"
if not exist "%CACHE_DIR%\" goto :CACHE_GONE
if "%PERSONAL%"=="1" (
    rd /s /q "%CACHE_DIR%" >nul 2>&1
    goto :CACHE_GONE
)
for /d %%D in ("%CACHE_DIR%\*") do rd /s /q "%%~fD" >nul 2>&1
for %%F in ("%CACHE_DIR%\*") do call :DELETE_CACHE_FILE "%%~fF"
rd "%CACHE_DIR%" >nul 2>&1
:CACHE_GONE

:: Search models left by the Hugging Face downloader of older versions
for %%M in (models--plhery--mobileclip2-onnx models--apple--coreml-mobileclip) do if exist "%USERPROFILE%\.cache\huggingface\hub\%%M\" rd /s /q "%USERPROFILE%\.cache\huggingface\hub\%%M" >nul 2>&1

:: Previews made for AI assistants
if exist "%TEMP%\rawviewer_ai_share\" rd /s /q "%TEMP%\rawviewer_ai_share" >nul 2>&1

if exist "%APPDATA%\RAWviewer\logs\" rd /s /q "%APPDATA%\RAWviewer\logs" >nul 2>&1
if "%PERSONAL%"=="1" (
    if exist "%APPDATA%\RAWviewer\" rd /s /q "%APPDATA%\RAWviewer" >nul 2>&1
    if exist "%USERPROFILE%\.rawviewer\" rd /s /q "%USERPROFILE%\.rawviewer" >nul 2>&1
    reg delete "HKCU\Software\RAWviewer" /f >nul 2>&1
)

if "%QUIET%"=="1" goto :DONE

set "UNINSTALL_MSG=RAWviewer has been removed."
if "%PERSONAL%"=="0" set "UNINSTALL_MSG=%UNINSTALL_MSG% Your looks, presets and settings were kept."
if "%APP_LEFT%"=="1" set "UNINSTALL_MSG=Some RAWviewer files could not be deleted because they are in use. Restart the PC, then delete what is left in the folder below."
if "%APP_LEFT%"=="0" if exist "%TARGET_DIR%\" set "UNINSTALL_MSG=%UNINSTALL_MSG% The folder below was left because it holds files RAWviewer did not install, or AI models."
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Add-Type -AssemblyName System.Windows.Forms;" ^
  "$text = $env:UNINSTALL_MSG;" ^
  "if (Test-Path -LiteralPath $env:TARGET_DIR) { $text += [Environment]::NewLine + [Environment]::NewLine + $env:TARGET_DIR };" ^
  "[System.Windows.Forms.MessageBox]::Show($text, 'Uninstall RAWviewer', 'OK', 'Information') | Out-Null"

:DONE
(goto) 2>nul & del "%~f0"

:DELETE_CACHE_FILE
set "FILE_NAME=%~nx1"
if /I "%FILE_NAME%"=="export_signature.png" exit /b 0
if /I "%FILE_NAME:~0,23%"=="people_clusters.sqlite3" exit /b 0
del /f /q "%~1" >nul 2>&1
exit /b 0
