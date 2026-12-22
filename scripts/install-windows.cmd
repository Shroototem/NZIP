@echo off
rem Installs nzip.exe for this user (no administrator needed) and opens .nz archives with it
rem when they are double-clicked. Keep this file beside nzip.exe and double-click it.
rem   install-windows.cmd remove     takes everything it installed away again
setlocal
set "DIR=%LOCALAPPDATA%\Programs\nzip"
set "KEY=HKCU\Software\Classes"
if /i "%~1"=="remove" goto remove

if not exist "%~dp0nzip.exe" (
    echo nzip.exe is not beside this file: %~dp0
    pause
    exit /b 1
)
if not exist "%DIR%" mkdir "%DIR%"
copy /y "%~dp0nzip.exe" "%DIR%\nzip.exe" >nul || goto failed
reg add "%KEY%\nzip.Archive" /ve /d "nzip archive" /f >nul || goto failed
reg add "%KEY%\nzip.Archive\shell\open\command" /ve /d "\"%DIR%\nzip.exe\" \"%%1\"" /f >nul || goto failed
reg add "%KEY%\.nz" /ve /d "nzip.Archive" /f >nul || goto failed
echo Installed %DIR%\nzip.exe; .nz files open with it.
pause
exit /b 0

:remove
reg delete "%KEY%\nzip.Archive" /f >nul 2>nul
reg delete "%KEY%\.nz" /f >nul 2>nul
del /q "%DIR%\nzip.exe" 2>nul
rmdir "%DIR%" 2>nul
echo Removed nzip.
pause
exit /b 0

:failed
echo Something went wrong; nzip may not be installed.
pause
exit /b 1
