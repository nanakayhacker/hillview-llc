@echo off
REM Removes the app from the dist folder next to this file, any shortcuts it
REM made, and the scratch BUILD folder under %LOCALAPPDATA%. Your captured
REM pit data and any exported workbooks live in a DIFFERENTLY NAMED folder,
REM %USERPROFILE%\.fieldcapture (see desktop/launcher.py's own comment on
REM why it's kept separate from the build scratch folder) -- deliberately
REM NOT touched here. Delete that yourself if you really want the data gone
REM too.
setlocal
set FINAL_APP=%~dp0dist\FieldCapture
set SCRATCH=%LOCALAPPDATA%\FieldCapture
if exist "%FINAL_APP%" rd /s /q "\\?\%FINAL_APP%"
if exist "%SCRATCH%\dist" rd /s /q "\\?\%SCRATCH%\dist"
if exist "%SCRATCH%\work" rd /s /q "\\?\%SCRATCH%\work"
if exist "%SCRATCH%\venv" rd /s /q "\\?\%SCRATCH%\venv"
for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "[Environment]::GetFolderPath('Desktop')"`) do del /q "%%D\FieldCapture.lnk" 2>nul
for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "[Environment]::GetFolderPath('Programs')"`) do del /q "%%D\FieldCapture.lnk" 2>nul
echo Removed %FINAL_APP%, the scratch build folder, and any shortcuts.
echo Your captured pit data and exports were kept, in %USERPROFILE%\.fieldcapture.
pause
