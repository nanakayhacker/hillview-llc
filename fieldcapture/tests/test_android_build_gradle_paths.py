"""
No Android SDK is available in this sandbox (the Android Gradle Plugin
and Chaquopy both need Google's Maven repo, dl.google.com, which this
environment's network policy blocks -- confirmed directly: `gradle tasks`
fails at plugin resolution, before any of this project's own code is even
read). A real Gradle/Chaquopy build therefore cannot be run or verified
here, unlike the Windows side where PyInstaller is pure pip and a real
build and run were both possible -- see docs/ANDROID_APP.md for exactly
what that boundary is and what still needs a machine with Android Studio.

What CAN be verified without Gradle or the SDK: that every relative path
android/app/build.gradle's Copy tasks reference actually resolves to a
real file or directory on disk, from android/app/'s own location (the
one Gradle itself would use). This is the Android equivalent of
test_launcher_spec.py's manifest check for the Windows side, and it
protects the same thing: a future rename of core/, db/, webapp/, or the
amop/alluvial_mcp files, that would otherwise only be discovered the next
time someone actually has a machine to run this build on.
"""
from pathlib import Path

ANDROID_APP_DIR = Path(__file__).resolve().parent.parent / "android" / "app"


def test_fieldcapture_package_sources_exist():
    for pkg in ("core", "db", "webapp"):
        source = (ANDROID_APP_DIR / ".." / ".." / pkg).resolve()
        assert source.is_dir(), f"build.gradle's copyPython_{pkg} source does not exist: {source}"


def test_amop_grade_module_sources_exist():
    amop_root = (ANDROID_APP_DIR / ".." / ".." / ".." / "amop" / "alluvial_mcp").resolve()
    for relative in ("__init__.py", "core/__init__.py", "core/grade.py"):
        path = amop_root / relative
        assert path.is_file(), f"build.gradle's copyPython_amop source does not exist: {path}"


def test_requirements_android_file_exists_and_excludes_dev_tools():
    req_path = (ANDROID_APP_DIR / ".." / ".." / "requirements-android.txt").resolve()
    assert req_path.is_file()
    dependency_lines = [
        line.strip().lower()
        for line in req_path.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert any("flask" in line for line in dependency_lines)
    for dev_tool in ("pytest", "pyinstaller", "pywebview"):
        assert not any(dev_tool in line for line in dependency_lines), (
            f"{dev_tool} has no business being installed onto a phone"
        )


def test_android_manifest_declares_internet_permission():
    """The one permission this app needs for a reason that looks wrong at
    a glance (a loopback-only app asking for INTERNET) -- regression-
    guarded here because the real betpredictor project lost a working
    build to removing it once, on the (incorrect) theory that it wasn't
    needed. See AndroidManifest.xml's own comment for the full story."""
    manifest = (ANDROID_APP_DIR / "src" / "main" / "AndroidManifest.xml").read_text()
    assert 'android:name="android.permission.INTERNET"' in manifest


def test_network_security_config_permits_cleartext_for_loopback():
    config = (ANDROID_APP_DIR / "src" / "main" / "res" / "xml" / "network_security_config.xml").read_text()
    assert 'cleartextTrafficPermitted="true"' in config


def test_no_xml_resource_file_has_a_double_hyphen_inside_a_comment_body():
    """A real Gradle build on CI caught this one, not this sandbox: XML
    forbids `--` anywhere inside a comment's body, not only at its `<!--`/
    `-->` delimiters. `themes.xml` named two CSS custom properties by
    their real syntax (`--accent`, `--accent-dark`) inside a comment,
    which `android-actions`' resource merge step rejected outright
    (`Error: The string "--" is not permitted within comments.`). Checked
    here for every XML file in the Android project, not just the one that
    broke, since nothing about this is specific to themes.xml."""
    import re

    android_dir = Path(__file__).resolve().parent.parent / "android"
    violations = []
    for path in android_dir.rglob("*.xml"):
        if ".gradle" in path.parts:
            continue
        text = path.read_text()
        for match in re.finditer(r"<!--(.*?)-->", text, re.S):
            if "--" in match.group(1):
                violations.append(str(path.relative_to(android_dir)))
    assert violations == [], f"XML comment(s) contain a bare '--' in their body: {violations}"
