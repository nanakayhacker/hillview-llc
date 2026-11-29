# Running this as a double-click desktop app (no terminal)

This packages the Flask app into a real native window (via `pywebview`) --
no browser tabs, no address bar, no typing commands after the one-time
build step below.

## What's actually verified, and what still needs a real Windows machine

This was built and tested in a Linux sandbox with no Windows machine
available. Being honest about exactly what that does and doesn't prove,
rather than claiming more than was actually checked:

**Verified here, for real, not just by inspection:**
- A real `pyinstaller desktop/launcher.spec` build completes successfully
  (producing a Linux executable in this sandbox, since PyInstaller itself
  is cross-platform -- the spec file and its logic are identical to what
  a Windows build would run).
- The built, frozen executable actually starts: its Flask server comes
  up, serves the real dashboard page over HTTP, with its templates and
  stylesheet found correctly, its SQLite schema loaded correctly, and the
  one cross-project import (`core/remarks_classifier.py`'s use of
  `amop/alluvial_mcp/core/grade.py`) resolving correctly -- all three of
  which depend on the frozen-vs-source path-resolution fixes in
  `webapp/app.py`, `db/repository.py` and `core/remarks_classifier.py`,
  and all three of which would otherwise be exactly the kind of bug that
  only shows up after a real build, with no earlier signal.
  (`tests/test_real_pyinstaller_build.py`, skipped automatically if
  PyInstaller isn't installed; `tests/test_launcher_spec.py` additionally
  checks every file the spec lists as data actually exists on disk,
  without needing PyInstaller at all.)

**NOT verified, and can't be from here -- needs confirming on a real
Windows machine:**
- The native window itself. `pywebview` on Windows uses the system's
  WebView2 component; this sandbox has no Windows, no WebView2, and no
  display at all, so `webview.start()` was never actually exercised past
  being importable.
- Windows-specific build behaviour: the 260-character path handling in
  `build_windows.bat`, antivirus/Windows Defender flagging an unsigned
  fresh build, the robocopy-based placement step.

If the app doesn't open a window on the first try on your machine, see
**Troubleshooting** below -- tell me the exact error and it gets fixed.

## One-time build step (Windows)

You need Python 3.10 or newer installed once, from
[python.org/downloads](https://python.org/downloads/) -- during install,
check **"Add python.exe to PATH"**.

Then: **double-click `desktop\build_windows.bat`**. A command window will
open, do its thing for a few minutes (it's installing dependencies,
running the test suite, and building), and tell you when it's done. You
will not need to type anything into it.

## Running it from then on

When the build finishes, the finished app is in a folder named **`dist`**,
right next to `build_windows.bat`, on whatever drive you keep the project
on:

```
desktop\dist\FieldCapture\FieldCapture.exe
```

**Nothing is installed onto drive C or anywhere else** -- no copy into
your user profile, no Start Menu entry unless you ask for one. The script
opens Explorer with the program highlighted, offers (default: no) to put
a shortcut to it on your Desktop, and asks whether to start it right
away. You can move the whole `dist` folder anywhere you like; the `.exe`
needs the `_internal` folder next to it, so move the folder, not just the
file.

(The heavy build work is assembled in a short *scratch* folder,
`%LOCALAPPDATA%\FieldCapture` -- the virtual environment and a temporary
build -- to stay under Windows' 260-character path limit. Those are only
build files, never your captured data: see the next section.)

To remove the app later, run `desktop\uninstall_windows.bat` -- it deletes
`dist\FieldCapture` and the scratch build folder, plus any shortcuts. Your
captured pit data is kept (see below).

## Where your data lives

Every pit, interval, block and export you create is stored in
**`%USERPROFILE%\.fieldcapture\fieldcapture.db`** (a plain SQLite file)
and **`%USERPROFILE%\.fieldcapture\exports\`** -- deliberately a
*different*, separately-named folder from the build's own scratch space
(`%LOCALAPPDATA%\FieldCapture`), so that rebuilding, updating, or
uninstalling the app can never touch it. Back up `.fieldcapture.db` the
same way you'd back up any other important file -- copy it somewhere
safe periodically, especially before a big re-logging session.

## Troubleshooting

**If the finished program is missing** (the build tells you so, with
these steps): Windows Security sometimes removes a freshly built program
that is not digitally signed. Open Windows Security, then Virus and
threat protection, then Protection history, find `FieldCapture.exe`, and
choose Restore (or Allow on device). To stop it happening again, add
exclusions for `%LOCALAPPDATA%\FieldCapture` and the `dist` folder (Virus
and threat protection settings, then Exclusions), and run
`build_windows.bat` again.

**If the app window never opens, or opens blank**: this is the one piece
this sandbox genuinely could not test (see above). Try running
`desktop\dist\FieldCapture\FieldCapture.exe` from a Command Prompt window
instead of double-clicking it, so any error message stays visible instead
of the window just closing -- then report that exact text. The most
likely cause is a missing or very old WebView2 runtime; Windows 11 and
recent Windows 10 updates include it, but if yours doesn't, Microsoft's
WebView2 Runtime installer (search "WebView2 Runtime download") adds it
in under a minute.

**If the build itself fails**: the script's own on-screen messages name
the specific failure (dependency install, the test suite, or the
PyInstaller step itself) and what to do about it -- copy that text if
asking for help.

Double-click `FieldCapture.exe` in `dist\FieldCapture`. That's it -- no
terminal.
