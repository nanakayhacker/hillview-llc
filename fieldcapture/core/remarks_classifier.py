"""
Module 1's "algorithmic text classification system" for `Recovery
REMARKS`. Built by pulling every one of the 186 distinct real values out
of `LOGGING_DATA_PURUNI_29NOV_Project.xlsx!PITS DATA` and normalising each
on two orthogonal axes instead of hand-picking categories:

1. **Significance/abundance tag** -- how much gold, qualitatively
   (No washing / Nil / Below detection / Traces / Relics / Visible-specks
   / Recovered-plain).
2. **Particle-size descriptor** -- reuses `detect_present_classes` from
   `amop/alluvial_mcp/core/grade.py` (the Coarse/Medium/Fine/Very fine/
   Submicroscopic taxonomy, including its "intermix of A and B" vs.
   "A - B" dash-range grammar and typo tolerance), rather than writing a
   second, divergent parser for the almost-identical vocabulary that
   appears in both sheets.

The two axes combine into a small set of canonical phrases -- the actual
dropdown list the geologist sees -- with the mapping that produced each
one kept alongside it (`REMARK_MAPPING_LOG`), so the taxonomy is
auditable rather than a black box, and extensible the moment a genuinely
new combination shows up in future logging.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

# `amop/` is a sibling project in this same repo checkout -- imported
# directly rather than copy-pasted, so the two sheets' size-class parsing
# can never silently drift apart. If `amop/` is ever split into its own
# package, this becomes a declared dependency instead of a path hack.
# Three different runtimes need three different ways to find it:
#
# - PyInstaller's --onedir build (desktop/launcher.spec) loads this module
#   straight out of a compressed archive rather than a real file on disk,
#   so a `__file__`-relative walk up to a SIBLING project folder would not
#   find it there even if the folder existed next to the .exe -- which it
#   doesn't, unless explicitly bundled. The spec bundles exactly the few
#   `alluvial_mcp` files this import needs, rooted at `sys._MEIPASS`.
# - Chaquopy (android/app/build.gradle) copies those same few files to
#   `src/main/python/amop/alluvial_mcp/...` -- a SIBLING of this project's
#   own `core/`/`db`/`webapp` WITHIN the same tree it stages on the
#   device, not a project-level sibling folder to escape into (Chaquopy's
#   extracted source tree has no such sibling "amop" project to escape
#   into in the first place). Unlike PyInstaller's archive-based loading,
#   Chaquopy extracts real files and `__file__` reliably reflects their
#   actual on-device path, so a plain `__file__`-relative lookup within
#   that SAME staged root is safe here -- it only needs to look two levels
#   up (out of `core/`) rather than three. Detection note, flagged for
#   confirmation on a real device: Chaquopy is documented to report
#   `sys.platform == "android"`; `"ANDROID_ARGUMENT" in os.environ` is
#   checked too as a second signal, since that can't be verified from
#   this sandbox (no Android device available) and a wrong guess here
#   would surface as an ImportError at first launch, not at build time.
# - Plain source / desktop dev (this repo checkout, unpackaged): `amop/`
#   really is a project-level sibling of `fieldcapture/` to walk up and
#   over to -- three levels up from this file, through `core/` and
#   `fieldcapture/` themselves.
import os as _os  # noqa: E402

if getattr(sys, "frozen", False):
    _AMOP_ROOT = Path(sys._MEIPASS) / "amop"  # type: ignore[attr-defined]
elif sys.platform == "android" or "ANDROID_ARGUMENT" in _os.environ:
    _AMOP_ROOT = Path(__file__).resolve().parent.parent / "amop"
else:
    _AMOP_ROOT = Path(__file__).resolve().parent.parent.parent / "amop"
if str(_AMOP_ROOT) not in sys.path:
    sys.path.insert(0, str(_AMOP_ROOT))

from alluvial_mcp.core.grade import SIZE_CLASSES, detect_present_classes  # noqa: E402

_SIZE_NAME_BY_INDEX: dict[int, str] = {c.index: c.name.lower() for c in SIZE_CLASSES}
_SIZE_ORDER: tuple[int, ...] = tuple(sorted(_SIZE_NAME_BY_INDEX))

# Public, for the UI's particle-size checkboxes: (index, display name).
SIZE_CLASS_OPTIONS: tuple[tuple[int, str], ...] = tuple(
    (i, _SIZE_NAME_BY_INDEX[i].capitalize()) for i in _SIZE_ORDER
)

Significance = str  # one of the SIGNIFICANCE_* constants below

NO_WASHING: Significance = "No washing"
NIL: Significance = "Nil / no Au observed"
BELOW_DETECTION: Significance = "Below detection (<0.001 g/m3, insignificant mass)"
TRACES_INSIGNIFICANT: Significance = "Traces (insignificant mass)"
TRACES_SIGNIFICANT: Significance = "Traces (significant mass)"
RELICS: Significance = "Relics"
VISIBLE_SPECKS: Significance = "Visible / specks"
RECOVERED: Significance = "Recovered"

# Public, for the UI's Significance dropdown -- built from the constants
# above, not retyped, so the two can never drift apart.
SIGNIFICANCE_OPTIONS: tuple[Significance, ...] = (
    NO_WASHING, NIL, BELOW_DETECTION, TRACES_INSIGNIFICANT, TRACES_SIGNIFICANT, RELICS, VISIBLE_SPECKS, RECOVERED,
)

# Typos observed in the real column, corrected explicitly rather than via
# a fuzzy matcher -- deterministic and auditable beats "probably right".
_TYPO_FIXES: tuple[tuple[str, str], ...] = (
    (r"insiginificant", "insignificant"),
    (r"insignificnt", "insignificant"),
    (r"oobserved", "observed"),
    (r"obeserved", "observed"),
    (r"masrshy", "marshy"),
    # The next three are real rows missing their first letter (a one-off
    # transcription/paste slip, not a fuzzy guess -- "elics"/"races" aren't
    # words on their own, and "ver fined" isn't a size class): found by a
    # full-dataset audit of all 201 distinct Recovery REMARKS values, where
    # these were the only ones still falling through to the RECOVERED
    # default with no particle-size words detected. See docs/DATA_ISSUES.md.
    (r"^elics of", "relics of"),
    (r"^elic of", "relic of"),
    (r"\brelcis of\b", "relics of"),
    (r"^races of", "traces of"),
    (r"\bver fined grained\b", "over fine grained"),
    # Found while mapping the Asunafu historical log's "Grade Comment"
    # column (scripts/import_asunafu_historical.py) -- a single real
    # "Nill" typo for "Nil".
    (r"\bnill\b", "nil"),
)


def _normalize(text: str) -> str:
    out = text.lower().strip()
    for pattern, fix in _TYPO_FIXES:
        out = re.sub(pattern, fix, out)
    out = re.sub(r"\s+", " ", out)
    return out


@dataclass(frozen=True)
class CanonicalRemark:
    significance: Significance
    size_classes: frozenset[int]

    @property
    def canonical_id(self) -> str:
        sizes = "-".join(str(i) for i in sorted(self.size_classes)) or "none"
        return f"{self.significance}|{sizes}"

    @property
    def display_text(self) -> str:
        size_desc = _size_phrase(self.size_classes)
        if self.significance in (NO_WASHING, NIL):
            return self.significance if not size_desc else f"{self.significance} ({size_desc})"
        if self.significance == BELOW_DETECTION:
            return f"{self.significance}" + (f" -- {size_desc} Au particles observed" if size_desc else "")
        if not size_desc:
            return self.significance
        if self.significance == RECOVERED:
            return f"{size_desc.capitalize()} Au particles observed"
        return f"{self.significance} of {size_desc} Au particles observed"


def _size_phrase(classes: frozenset[int]) -> str:
    if not classes:
        return ""
    names = [_SIZE_NAME_BY_INDEX[i] for i in _SIZE_ORDER if i in classes]
    if len(names) == 1:
        return f"{names[0]} grained"
    return "intermix of " + " and ".join(names) + " grained"


def classify_significance(normalized_text: str) -> Significance:
    """Order matters: a "no washing"/"nil" state takes priority over any
    particle-size words that might accidentally co-occur, and "below
    detection" (bdl/<0.001) is checked before the plainer "traces"
    keyword, since real rows combine both (`"<0.001 (bdl);traces of fine
    grained Au particles observed"`)."""
    t = normalized_text
    if "no washing" in t:
        return NO_WASHING
    if re.search(r"\bnil\b", t) and "traces" not in t:
        return NIL
    if "bdl" in t or "<0.001" in t or "< 0.001" in t:
        return BELOW_DETECTION
    if "traces" in t or "trace" in t:
        return TRACES_SIGNIFICANT if "significant mass" in t and "insignificant" not in t else TRACES_INSIGNIFICANT
    if "relic" in t:
        return RELICS
    if "visible" in t or "speck" in t:
        return VISIBLE_SPECKS
    return RECOVERED


def classify(raw_text: str | None) -> CanonicalRemark:
    if not raw_text:
        return CanonicalRemark(significance=NIL, size_classes=frozenset())
    normalized = _normalize(raw_text)
    significance = classify_significance(normalized)
    size_classes = frozenset(detect_present_classes(normalized))
    return CanonicalRemark(significance=significance, size_classes=size_classes)


def build_canonical_dropdown(raw_values: list[str]) -> dict[str, CanonicalRemark]:
    """Collapses any list of real free-text Recovery Remarks into the
    canonical dropdown: `{canonical_id: CanonicalRemark}`. Run once over
    the historical `PITS DATA!Recovery REMARKS` column to seed
    `lookup_recovery_remarks`; the resulting dict is small enough to
    review by eye (see `docs/RECOVERY_REMARKS_TAXONOMY.md`)."""
    out: dict[str, CanonicalRemark] = {}
    for raw in raw_values:
        remark = classify(raw)
        out.setdefault(remark.canonical_id, remark)
    return out


def mapping_log(raw_values: list[str]) -> list[tuple[str, str, str]]:
    """`(original_text, canonical_id, canonical_display_text)` for every
    distinct raw value -- the audit trail backing `build_canonical_
    dropdown`, so no mapping is a black box."""
    seen: set[str] = set()
    log: list[tuple[str, str, str]] = []
    for raw in raw_values:
        if raw in seen:
            continue
        seen.add(raw)
        remark = classify(raw)
        log.append((raw, remark.canonical_id, remark.display_text))
    return log
