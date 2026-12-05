# Deliberately not empty of meaning: this file's mere EXISTENCE is the
# fix for a real, confirmed-on-CI bug, not boilerplate.
#
# `gempy_engine`'s own PyPI distribution ships its OWN top-level `tests`
# package (tests/conftest.py, tests/__init__.py, etc. -- its own test
# suite, mistakenly included in the installed wheel/sdist, a real
# upstream packaging defect). Once `gempy_engine` is installed, Python's
# import system sees a `tests` directory with `__init__.py` sitting in
# site-packages.
#
# Before this file existed, OUR `tests/` directory had no `__init__.py`,
# so Python treated it as a namespace package: when resolving `import
# tests` (e.g. `tests/test_remarks_classifier.py`'s own
# `from tests.conftest import WORKBOOKS_DIR`), the import system scans
# every `sys.path` entry for a directory named `tests`, and a REGULAR
# package (one with `__init__.py`) found ANYWHERE in that scan wins
# outright over a bare namespace portion collected from an earlier
# entry -- regardless of `sys.path` order. `gempy_engine`'s installed
# `tests/__init__.py` was exactly such a regular package, so it silently
# shadowed this directory, and `test_remarks_classifier.py` imported
# `gempy_engine`'s own `conftest.py` instead of this project's --
# reproduced locally by planting a throwaway `tests/__init__.py` in
# site-packages and watching the exact same ImportError appear, then
# confirmed gone once this file existed.
#
# Giving THIS directory its own `__init__.py` makes it a regular package
# too, found at the very first (and highest-priority) `sys.path` entry
# (this project's own root, inserted by `tests/conftest.py`), so the
# scan resolves -- and stops -- here, before site-packages is ever
# consulted. This is the standard, correct fix for third-party test-
# suite shadowing, not a workaround.
