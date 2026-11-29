@echo off
REM One-time build step: turns this project into a double-click app.
REM The FINISHED APP is placed in a folder named "dist" right NEXT TO THIS FILE
REM (desktop\dist\FieldCapture\FieldCapture.exe), on whatever drive you keep
REM this project on -- nothing is installed onto drive C. The heavy build work
REM happens in a short scratch folder (see APP_ROOT below), which only ever
REM holds temporary build files; the app itself lives in dist.
REM
REM You only need to run this once (and again if you edit the code). If a run
REM built the app but stopped before it reached dist, run place_built_app.bat
REM instead of building again.
REM Double-click this file, or run it from a terminal -- either works.
REM Requires Python 3.10+ installed from https://python.org (the "Add
REM python.exe to PATH" box must be checked during its install).

setlocal
cd /d "%~dp0\.."

REM The virtual environment deliberately does NOT live inside this project
REM folder -- it lives at a short, fixed path instead, for the same reason
REM the betpredictor project's own build script does this: wherever you've
REM put this project folder (which can be long -- "Desktop\MY FIELD DATA
REM APP\<your folder name>\..."), pip and PyInstaller both have to write
REM paths nested several folders deep under it, and Windows' 260-character
REM MAX_PATH limit can be exceeded well before anything is actually wrong
REM with your project or your connection. A short, fixed path sidesteps that
REM regardless of where this project folder sits, and is reused across
REM rebuilds (even after moving/renaming the project folder), making repeat
REM builds faster too.
set VENV_DIR=%LOCALAPPDATA%\FieldCapture\venv
set APP_ROOT=%LOCALAPPDATA%\FieldCapture
set DIST_DIR=%APP_ROOT%\dist
set WORK_DIR=%APP_ROOT%\work

REM "build_windows.bat place-only" (what place_built_app.bat runs) skips the
REM build and only places an app an earlier run already built.
if /i "%~1"=="place-only" goto place_section

REM Remove the previous SCRATCH build first. The finished app in the dist
REM folder next to this file is only replaced at the very end, once the new
REM build has succeeded, so a failed build never destroys the app you
REM already have. The \\?\ prefix tells Windows to bypass its 260-character
REM path limit for this one command, no admin rights or system-wide setting
REM needed.
if exist "desktop\build" (
    rd /s /q "\\?\%cd%\desktop\build" 2>nul
)
if exist "%DIST_DIR%" (
    rd /s /q "\\?\%DIST_DIR%" 2>nul
)
if exist "%WORK_DIR%" (
    rd /s /q "\\?\%WORK_DIR%" 2>nul
)
if exist "%DIST_DIR%" (
    echo.
    echo Could not fully remove the previous scratch build in %DIST_DIR% -- if
    echo FieldCapture.exe is still running, close it first, then run this
    echo script again.
    pause
    exit /b 1
)

echo === Creating a virtual environment ===
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    py -3 -m venv "%VENV_DIR%" || python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo.
        echo Could not create a virtual environment. Is Python 3.10+ installed
        echo and on your PATH? Get it from https://python.org/downloads/
        pause
        exit /b 1
    )
)
call "%VENV_DIR%\Scripts\activate.bat"

REM A slow/unstable connection can time out a download partway through --
REM these two flags make pip wait longer and retry more before giving up.
set PIP_OPTS=--timeout 120 --retries 10

echo === Upgrading pip/setuptools/wheel ===
python -m pip install %PIP_OPTS% --upgrade pip setuptools wheel

echo === Installing dependencies (this can take a few minutes) ===
set ATTEMPT=1
:install_retry
echo --- attempt %ATTEMPT% of 3 ---
pip install %PIP_OPTS% -r requirements.txt
if not errorlevel 1 goto install_done
if %ATTEMPT% geq 3 goto install_failed
set /a ATTEMPT+=1
echo --- that attempt failed, retrying (pip keeps what it already downloaded) ---
goto install_retry

:install_failed
echo.
echo Dependency install failed three times in a row -- see the error above.
echo This is almost always your internet connection, not this project; once
echo it's stable, just run this script again (pip keeps everything it
echo already downloaded).
pause
exit /b 1

:install_done

echo === Verifying the engine against the golden test fixtures ===
python -m pytest tests -q -m "not slow"
if errorlevel 1 (
    echo.
    echo [ERROR] One or more tests failed. The app may not compute correctly
    echo         on this machine. Please report this output before continuing.
    pause
    exit /b 1
)
echo [OK] All tests passed.

echo === Building the app (this can take a few minutes) ===
pyinstaller desktop\launcher.spec --noconfirm --distpath "%DIST_DIR%" --workpath "%WORK_DIR%"
if errorlevel 1 (
    echo.
    echo The build failed -- see the error above, or check
    echo docs\DESKTOP_APP.md for troubleshooting.
    pause
    exit /b 1
)

REM ---------------------------------------------------------------------
REM PLACE the finished app in a folder named "dist" right next to this file,
REM on the same drive as the project, and prove the .exe is really there.
REM Nothing is installed onto drive C or anywhere else.
REM ---------------------------------------------------------------------
:place_section
set "BUILT_EXE=%DIST_DIR%\FieldCapture\FieldCapture.exe"
set "FINAL_DIR=%~dp0dist"
set "FINAL_APP=%FINAL_DIR%\FieldCapture"
set "FINAL_EXE=%FINAL_APP%\FieldCapture.exe"
REM The \\?\ prefix lets the copy go past the 260-character limit (not valid
REM for a network path starting with two backslashes, where it is left off).
set LONGPATH=\\?\
if "%FINAL_DIR:~0,2%"=="\\" set LONGPATH=

if /i "%~1"=="place-only" if not exist "%BUILT_EXE%" goto nothing_to_place
if not exist "%BUILT_EXE%" goto exe_missing

echo === Placing the app in %FINAL_DIR% ===
REM A previous copy in dist is removed first so the new one lands cleanly.
if exist "%FINAL_APP%" echo Removing the previous copy of the app from dist - this can take a minute...
if exist "%FINAL_APP%" rd /s /q "%LONGPATH%%FINAL_APP%" 2>nul
if exist "%FINAL_APP%" goto old_copy_stuck
if not exist "%FINAL_DIR%" mkdir "%FINAL_DIR%"

REM FASTEST: when dist is on the same drive as the build, the finished folder
REM is simply MOVED (a rename, however many files it holds) instead of
REM copied file by file, which antivirus scanning can slow to a crawl.
if /i not "%FINAL_DIR:~0,2%"=="%DIST_DIR:~0,2%" goto place_by_copy
move "%DIST_DIR%\FieldCapture" "%FINAL_APP%" >nul 2>&1
if exist "%FINAL_EXE%" goto placed
echo A quick move was not possible, so the app is being copied instead.

:place_by_copy
echo Copying the app - on a slow disk or with antivirus scanning this can take several minutes. Errors, if any, are shown below.
REM /R:2 /W:2 matters: robocopy's default is to retry a locked file ONE
REM MILLION times, 30 seconds apart, which looks exactly like a hang.
REM /MT:32 copies 32 files at once.
robocopy "%DIST_DIR%\FieldCapture" "%LONGPATH%%FINAL_APP%" /E /MT:32 /R:2 /W:2 /NFL /NDL /NJH /NP
if errorlevel 8 goto place_failed

:placed
if not exist "%FINAL_EXE%" goto exe_missing

echo.
echo === Done: the app is in the dist folder next to build_windows.bat ===
echo Program: %FINAL_EXE%
dir "%FINAL_EXE%" | find /i "FieldCapture.exe"
echo.
echo Nothing was installed anywhere else. To use the app, double-click
echo FieldCapture.exe in that folder, or move the whole dist folder wherever
echo you like.
echo Your captured pit data lives in %USERPROFILE%\.fieldcapture\fieldcapture.db
echo and is NOT touched by building or removing the app. To remove the app
echo later, run desktop\uninstall_windows.bat.
echo.
REM Show the file in Explorer, then offer a shortcut and to start it right away.
explorer /select,"%FINAL_EXE%"
choice /C YN /T 15 /D N /M "Also put a shortcut to it on your Desktop"
if not errorlevel 2 powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_shortcuts.ps1" -ExePath "%FINAL_EXE%" -DesktopOnly
choice /C YN /T 20 /D Y /M "Start the app now"
if not errorlevel 2 start "" "%FINAL_EXE%"
exit /b 0

:nothing_to_place
echo.
echo There is no finished build to place: %BUILT_EXE% does not exist.
echo Run build_windows.bat to build the app first.
pause
exit /b 1

:old_copy_stuck
echo.
echo The previous copy of the app in %FINAL_APP% could not be removed.
echo Close FieldCapture.exe and any Explorer window open inside that folder,
echo then run this script again. The freshly built program is still at:
echo %BUILT_EXE%
pause
exit /b 1

:place_failed
echo.
echo Some files could not be copied into %FINAL_DIR%. The usual causes are
echo FieldCapture.exe running, an Explorer window open inside that folder, or
echo antivirus holding a file - and a project folder whose full path is very
echo long. Close those and run this script again. The freshly built program
echo is still at: %BUILT_EXE%
pause
exit /b 1

:exe_missing
echo.
echo The build finished but FieldCapture.exe is not where it should be. The
echo most common cause is Windows Security removing a freshly built program
echo that is not digitally signed. To check: open Windows Security, then
echo Virus and threat protection, then Protection history, and look for
echo FieldCapture.exe. Choose Restore, or Allow on device. To prevent it, add
echo an exclusion for the folders %LOCALAPPDATA%\FieldCapture and %FINAL_DIR%
echo (under Virus and threat protection settings, Exclusions) and run this
echo script again. If nothing is in Protection history, copy this window's
echo text to whoever is helping you.
pause
exit /b 1
