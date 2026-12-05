# Building the Android app

This packages the SAME Flask app the Windows build runs (`webapp/app.py`
-- nothing reimplemented) into an Android APK: Chaquopy embeds a real
Python 3.13 interpreter in the app, `MainActivity` starts it on a
background thread via `server_boot.py`, waits for it to accept
connections, then points a `WebView` at it. Built following the exact
proven pattern from the user's own betpredictor project (same author, a
real published app using this same approach).

## What's actually verified, and what genuinely needs a real machine

Being honest about exactly what was checked here, the same way
`docs/DESKTOP_APP.md` is for the Windows build -- this is a materially
harder case to verify without extra hardware, and that boundary is
real, not glossed over:

**Verified here, for real:**
- `android/app/src/main/python/server_boot.py` is plain Python with no
  Android-specific imports -- MainActivity only ever passes it one plain
  string (`getFilesDir().getAbsolutePath()`). Its actual logic (binding
  the socket, the port-fallback loop, wiring that string into
  `create_app(db_path=..., exports_dir=...)`, surviving the Activity
  being recreated without starting a second server) was run directly,
  for real, on a background thread, serving real HTTP requests --
  `tests/test_android_server_boot.py`. This caught one real bug before
  it could ever reach a device: the port-fallback loop only caught
  `OSError`, but werkzeug's `make_server` can instead print a message and
  call `sys.exit(1)` when a port is already bound (confirmed directly,
  by binding `PORT` with a plain socket first and watching `start()` fail
  outright instead of trying the next port) -- fixed by also catching
  `SystemExit`, matching what the betpredictor project's own
  `server_boot.py` already does for exactly this reason.
- `core/remarks_classifier.py`'s Chaquopy-specific import path (the
  cross-project `amop/alluvial_mcp/core/grade.py` dependency, staged at a
  different relative location than either the plain-source or the
  PyInstaller-frozen case) was exercised directly by loading a real copy
  of the module from a throwaway directory shaped like Chaquopy's actual
  on-device layout -- `tests/test_frozen_paths.py`.
- Every relative path `android/app/build.gradle`'s `Copy` tasks reference
  (the `core`/`db`/`webapp` packages, the three `amop` files,
  `requirements-android.txt`) was confirmed to resolve to a real file or
  directory on disk from `android/app/`'s own location --
  `tests/test_android_build_gradle_paths.py`. The same tests also
  regression-guard the two hard-won, easy-to-accidentally-remove manifest
  details below.

**Confirmed blocked here, then verified instead by `.github/workflows/
android-build.yml` on GitHub's own runners -- a real machine with real
network access and the real Android SDK:**
- This sandbox's network policy blocks `dl.google.com` (Google's own
  Maven repository), which both the Android Gradle Plugin and Chaquopy
  need to resolve -- confirmed directly, not assumed: `gradle tasks`
  failed at the very first step, resolving the `com.android.application`
  plugin, before any of this project's own Gradle or Python code was even
  read:
  ```
  Plugin [id: 'com.android.application', version: '8.5.2', apply: false] was not found...
  ```
  That's a materially different situation from the Windows build, where
  PyInstaller is a plain `pip install` and a complete real build, and a
  real run of the frozen executable, were both possible in this same
  sandbox. The Gradle wrapper (`gradlew`/`gradlew.bat`/`gradle/wrapper/`)
  is committed specifically so a real machine -- a GitHub Actions runner,
  or your own, or Android Studio's own managed Gradle -- doesn't need
  this sandbox's own `gradle` install or guess a compatible version.
- `.github/workflows/android-build.yml` runs on every push/PR touching
  `fieldcapture/android/**` (and `workflow_dispatch` on demand): it runs
  the Python test suite, then `./gradlew assembleDebug` on a real Ubuntu
  runner with the Android SDK, and uploads the resulting APK as a build
  artifact. Check that workflow's latest run for the actual current
  status -- this file is not updated retroactively to match it.
- **This succeeded for real**, on the first clean real machine this
  project ever ran on: [run
  46313062123](https://github.com/nanakayhacker/hillview-llc/actions/runs/46313062123)
  produced a genuine `fieldcapture-debug-apk` build artifact (23.3 MB).
  Getting there took four iterations, each a real bug this sandbox could
  not have caught -- `android-actions/setup-android@v3` crashing on a
  legacy SDK package Google removed years ago; Chaquopy needing a real
  Python 3.13 on the build machine itself (separate from the Python it
  embeds in the APK); and `themes.xml`'s own comment containing a bare
  `--`, which XML forbids anywhere inside a comment body, not only at its
  delimiters. Each is now a permanent regression test or a documented
  workflow step, not just a one-off fix.

**Real device bug found and fixed (the exact risk the rest of this
section already warned about):** a user installed a real built APK on a
real phone and the app failed to start outright -- "The backend could
not start" / `ModuleNotFoundError: No module named 'numpy'`, raised
from inside `java.chaquopy.import_override`, before a single HTTP
request was ever served. Root cause: Module 4B's `core/geostatistics.
py` has a real, substantial `import numpy as np` at its own module
top; `core/mre_geospatial.py` used to import names from it at ITS OWN
module top too; and `webapp/app.py` imports names from `core.
mre_geospatial` at ITS OWN top -- so merely importing `webapp.app`
(which `server_boot.py` does unconditionally at launch) pulled in
numpy eagerly, which `requirements-android.txt` deliberately does not
install (same reasoning as geopandas/rasterio/shapely/fiona/pyproj --
Module 4B's boundary-polygon upload step is Desktop-only regardless).
CI's own `android-build.yml` could never have caught this -- confirmed
in this same file's own words above, it has no emulator or device, only
`./gradlew assembleDebug` succeeding, which says nothing about whether
the built APK can actually START. Fixed by making `core/mre_geospatial.
py`'s own import of `core.geostatistics` lazy -- done only inside the
two functions that actually construct/call its names at runtime
(`samples_from_pits`, `estimate_target`) -- the same lazy-import
pattern `core/gis.py` and `core/mapping.py` already use for geopandas/
rasterio/shapely, for exactly this reason. Verified two ways: directly,
by reverting the fix and confirming the exact same traceback shape
reproduces in a real subprocess with `numpy` blocked
(`tests/test_android_import_safety.py`); and this new test is now a
permanent regression guard, run on every `pytest` invocation (unlike
the Gradle-only CI job, it needs no Android SDK/emulator at all, since
the actual bug was never Android-specific in its mechanism -- it's a
plain CPython import-order problem, reproducible on any platform).

**Still NOT verified, and genuinely can't be without a device/emulator:**
- **The native app itself, running.** No Android SDK, no
  emulator, no physical device, no display at all are available here, so
  none of the following has been seen running, only written to match the
  betpredictor project's own working app as closely as possible:
  `MainActivity`'s WebView, progress bar, retry logic, and "still
  working" hint; the INTERNET permission actually being sufficient for a
  loopback socket on a real device; the network security config actually
  permitting the WebView's `http://127.0.0.1` request; Chaquopy actually
  finding and running the copied Python source at all.
- **Device-verified: pending.** The app-wide `WebView.DownloadListener`
  (see "Downloads" below -- covers the Export page's files and every
  Geospatial MRE report/shapefile) -- CI has confirmed it compiles and
  the APK builds (`android-build.yml`), but nobody has yet tapped a
  download link on an actual phone/emulator and confirmed a file lands
  in the system Downloads app. Needs checking on both a modern (API 29+,
  `MediaStore` path) and an older (API 24-28, `WRITE_EXTERNAL_STORAGE`
  permission-prompt path) device, if both are available.
- **Device-verified: pending.** `MainActivity`'s
  `WebChromeClient.onShowFileChooser` override (the GIS Maps and
  Geological Repository upload forms' "Choose File" buttons) -- a real,
  reported bug: a plain `WebView` never shows ANY system file-picker
  for an `<input type="file">` on its own, a well-documented Android
  gap, not something either upload form's own HTML/JS got wrong (the
  Windows build never had this problem, since pywebview's WebView2
  backend is just Edge, which has no such restriction). CI has
  confirmed the override compiles and the APK builds; nobody has yet
  tapped "Choose File" on an actual phone and confirmed the system
  picker opens and a picked file reaches the upload form. Needs
  checking on a real device -- this sandbox has none.

## Building it (needs a real machine)

1. Install [Android Studio](https://developer.android.com/studio) (it
   bundles a compatible Gradle and the Android SDK, and can download
   both without you managing paths by hand).
2. Open the `android/` folder as a project. Let Gradle sync -- this
   downloads the Android Gradle Plugin, Chaquopy, and the SDK platform/
   build-tools the first time, then pip-installs `requirements-android.txt`
   into the app via Chaquopy.
3. Build > Build Bundle(s) / APK(s) > Build APK(s), or `Run` with a
   connected device/emulator.
4. Install the resulting APK and open "FieldCapture". The first launch
   does Chaquopy's own one-off Python setup and can take longer than
   later launches -- the "Still working" banner is there specifically
   for that.

If grade.py's import fails at launch with an `ImportError` for
`alluvial_mcp`, the most likely cause is the `sys.platform == "android"`
detection in `core/remarks_classifier.py` not matching what this
specific Chaquopy/Python version actually reports (flagged in that
module's own comment as unverified on a real device) -- report the
exact error and the fix is a one-line condition change, not a redesign.

## Where data lives on the device

`fieldcapture.db` and any exported workbooks live in the app's own
private storage (`getFilesDir()`), passed explicitly from `MainActivity`
into `server_boot.start()`. That storage is cleared if the app is
uninstalled (normal Android behaviour for any app's private data), but
survives a plain app update/reinstall-over-itself.

**Downloads (Export page, and every Geospatial MRE report/shapefile)**:
every download link in this app (`webapp/app.py`'s
`/export/download/<filename>`, and the Geospatial MRE module's
`/mre-targets/<id>/report.<fmt>` and `/mre-targets/<id>/blocks.zip`, each
serving a `Content-Disposition: attachment` response) works as-is inside
the desktop pywebview window. A plain Android `WebView` does NOT
automatically save such a response anywhere on its own, so `MainActivity`
registers a `WebView.setDownloadListener`.

Real bug, found and fixed in this same pass: the first version of that
listener only recognised URLs starting with `/export/download/`, and
assumed the file it should save already sat on disk at
`getFilesDir()/exports/<filename>` -- true for Module 9's exports, but
not for the Geospatial MRE module's reports/shapefiles (`webapp/app.py`
writes those under a different, per-project directory), so tapping any
of THOSE download links silently did nothing. The listener now makes no
assumption about where a route chose to write its file: it re-fetches
the exact URL the WebView resolved (still our own loopback server) with
a plain `HttpURLConnection` GET, reading the real filename off the
response's own `Content-Disposition` header when the server sent one
(every route here does), and streams the response body straight into the
public Downloads folder -- via `MediaStore.Downloads` on Android 10+
(API 29, no permission needed, scoped storage handles it), or via the
legacy `Environment.DIRECTORY_DOWNLOADS` path plus a runtime-requested
`WRITE_EXTERNAL_STORAGE` permission on Android 9 and below (API 24-28).
This works uniformly for every current download route and any future one
added to `webapp/app.py`, without MainActivity needing to know anything
about that route's own on-disk layout.

**Device-verified: pending** -- see "What's actually verified" above.
CI (`android-build.yml`) confirmed this listener's Java compiles and the
APK builds; what's still missing is an actual phone/emulator tap-through
confirming a file lands in the system Downloads app, for both an
Export-page file and a Geospatial MRE report.
