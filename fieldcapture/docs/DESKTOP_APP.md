# Running this as a double-click desktop app (no terminal)

This packages the Flask app into a real native window (via `pywebview`) --
no browser tabs, no address bar, no typing commands after the one-time
build step below.

## What's actually verified, and what still needs YOUR real machine

This was built in a Linux sandbox with no Windows machine of its own, but
`.github/workflows/windows-build.yml` now runs the real build on GitHub's
own `windows-latest` runners -- a genuine Windows machine, not a
cross-compile or an emulation. Being honest about exactly what that does
and doesn't prove, rather than claiming more than was actually checked:

**Verified for real, on a real Windows machine (CI), not just by
inspection:**
- `pip install -r requirements.txt` succeeds on real Windows with the
  full dependency set, GIS stack included -- `geopandas`/`rasterio`/
  `fiona`/`pyproj`/`shapely` all have real Windows wheels with GDAL/PROJ
  bundled; this was a real open question going in, not assumed.
- The full test suite (`pytest -q -m "not slow"`) passes on real Windows.
- A real `pyinstaller desktop/launcher.spec` build produces a real
  `FieldCapture.exe` (confirmed: `dist\FieldCapture\FieldCapture.exe`
  exists, ~336 MB with all dependencies, including Module 6's GIS stack
  and Module 7's Plotly).
- That real `.exe`, run for real, starts its Flask server, which serves
  the real dashboard page over HTTP, with templates/stylesheet found
  correctly, SQLite schema loaded correctly, and the cross-project
  `amop/alluvial_mcp/core/grade.py` import resolving correctly --
  `tests/test_real_pyinstaller_build.py` run against the genuine Windows
  binary for the first time (previously only ever run against this
  sandbox's Linux stand-in). This also resolves a real open question:
  PyInstaller's `console=False` (a windowed, no-console build, needed so
  double-clicking the app never flashes a black terminal window) can
  make `sys.stdout`/`sys.stderr` unusable in some configurations -- which
  would have silently crashed the dev server's own startup banner. It
  did not: the real `.exe`'s stdout, piped to the test, reported its port
  correctly.
- `webview.start()` (the actual WebView2 initialization) ran without
  raising or crashing the process on a real Windows machine for the
  first time -- strong evidence the native window itself initializes
  correctly there, though this check (like the Linux one before it)
  confirms the process survives and serves pages, not that the window
  visually renders the page correctly end-to-end; nobody has looked at
  the window with their own eyes yet.
- `desktop/launcher.py`'s `_enable_downloads` turns on
  `webview.settings["ALLOW_DOWNLOADS"]` before the window opens --
  verified directly against the real `webview` package (it defaults to
  `False`, confirmed in this sandbox by printing `webview.settings`; the
  fix flips it and reads back `True`). Real bug report: without this,
  every report/export download (a `Content-Disposition: attachment`
  response -- Module 9's exports, every Geospatial MRE report and block
  shapefile) is silently refused by pywebview instead of showing the
  native Save As dialog a real browser tab would show.

**Still NOT verified -- genuinely needs you, on your own machine:**
- What the window actually looks like on screen, and whether it behaves
  correctly through real day-to-day use (navigating pages, uploading a
  GIS layer, generating a map, etc.) -- CI confirms the process runs and
  serves correctly, not that using it feels right.
- That `ALLOW_DOWNLOADS` actually produces a real Save As dialog, and a
  real file lands wherever you choose, on the real WebView2 backend --
  confirmed only that the setting itself takes effect against the real
  `webview` package, not that WebView2 honours it end-to-end on your
  machine.
- The exact `build_windows.bat` flow end-to-end on your own machine: its
  260-character path handling, whether Windows Defender/antivirus flags
  a fresh unsigned build (common for any small unsigned app -- see
  Troubleshooting), the shortcut-creation prompts, and the robocopy-based
  placement step -- CI's workflow builds the .exe directly rather than
  running that exact batch script, since the script's own venv/scratch
  bookkeeping is meant for a geologist's own machine, not a throwaway
  runner.

If the app doesn't open a window on the first try on your machine, see
**Troubleshooting** below -- tell me the exact error and it gets fixed.

## Already-built option

Every push to `main` that touches the desktop build runs
`.github/workflows/windows-build.yml` on a real Windows machine and
uploads the result (`FieldCapture.exe` plus `desktop/`'s own install/
uninstall/rebuild scripts, in the exact `dist\FieldCapture\...` layout
below) as that workflow run's `fieldcapture-windows` artifact on GitHub
Actions -- skipping the one-time build step entirely if you'd rather not
run it yourself. Unzip it anywhere and double-click
`dist\FieldCapture\FieldCapture.exe`.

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
