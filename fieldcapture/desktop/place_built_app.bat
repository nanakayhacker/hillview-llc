@echo off
REM Places an app that build_windows.bat has ALREADY built into the dist folder
REM next to these files, without building anything again. Use it if a build
REM finished building but stopped (or was closed) before the app reached the
REM dist folder. It looks in the same scratch folder the build uses,
REM %LOCALAPPDATA%\FieldCapture\dist.
call "%~dp0build_windows.bat" place-only
