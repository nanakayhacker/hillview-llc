"""
webapp/icons.py's own ICON_NAMES is the single source of truth for which
icon names exist; webapp/templates/_icon_sprite.html must define exactly
a matching <symbol id="icon-..."> for each one -- if the two ever drift
apart (a name added to one but not the other), an `{{ icon('x') }}` call
either raises (good, loud) or silently renders a `<use>` pointing at
nothing (bad, silent). These tests catch both directions, plus a typo'd
icon name anywhere in the real templates, directly -- not by hoping a
rendering test happens to exercise that one template.
"""
import re
from pathlib import Path

import pytest

from webapp.icons import ICON_NAMES, icon

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "webapp" / "templates"
SPRITE_PATH = TEMPLATES_DIR / "_icon_sprite.html"


def _sprite_symbol_ids() -> set[str]:
    text = SPRITE_PATH.read_text()
    return {m.group(1) for m in re.finditer(r'<symbol\s+id="icon-([a-z0-9-]+)"', text)}


def test_every_registered_icon_name_has_a_sprite_symbol():
    missing = ICON_NAMES - _sprite_symbol_ids()
    assert not missing, f"ICON_NAMES has names with no <symbol> in {SPRITE_PATH.name}: {missing}"


def test_every_sprite_symbol_is_a_registered_icon_name():
    orphans = _sprite_symbol_ids() - ICON_NAMES
    assert not orphans, f"{SPRITE_PATH.name} defines symbols ICON_NAMES doesn't know about: {orphans}"


def test_icon_renders_an_svg_use_element_with_the_requested_size():
    markup = icon("pit", size=28)
    assert '<use href="#icon-pit">' in markup
    assert 'width="28"' in markup and 'height="28"' in markup


def test_icon_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="unknown icon"):
        icon("not-a-real-icon")


def test_icon_applies_extra_css_classes():
    markup = icon("pit", css_class="brand-icon")
    assert 'class="icon brand-icon"' in markup


def test_no_template_calls_icon_with_an_unregistered_name():
    """Direct scan of every real template, not just the ones a rendering
    test happens to hit -- a typo like `icon('pitt')` would otherwise
    only surface the moment someone opens that one page."""
    pattern = re.compile(r"icon\(\s*['\"]([a-z0-9-]+)['\"]")
    bad: dict[str, set[str]] = {}
    for path in TEMPLATES_DIR.glob("*.html"):
        if path.name == "_icon_sprite.html":
            continue  # defines icons, isn't a consumer of icon(); its docstring just mentions the call pattern
        names = set(pattern.findall(path.read_text()))
        unknown = names - ICON_NAMES
        if unknown:
            bad[path.name] = unknown
    assert not bad, f"templates reference unknown icon names: {bad}"


def test_base_template_gives_every_nav_link_and_group_an_icon():
    """The nav is grouped into collapsible <details> clusters (Capture,
    Projects, Resource Estimation, GIS & Geology, Insights) plus one
    standalone Export link -- each real <a href> link AND each group's
    own <summary> must carry an icon() call, not just a flat count of
    the two (which a grouped nav, where summaries also call icon(),
    would make meaningless)."""
    base = (TEMPLATES_DIR / "base.html").read_text()
    nav_section = base.split("<nav>")[1].split("</nav>")[0]
    links = re.findall(r"<a\s+href=[^>]*>(.*?)</a>", nav_section, re.S)
    summaries = re.findall(r"<summary>(.*?)</summary>", nav_section, re.S)
    assert len(links) >= 15, "expected at least the 15 real module links"
    assert len(summaries) >= 1, "expected at least one nav group"
    for link_html in links:
        assert "icon(" in link_html, f"nav link missing an icon: {link_html!r}"
    for summary_html in summaries:
        assert "icon(" in summary_html, f"nav group summary missing an icon: {summary_html!r}"


def test_favicon_file_exists_and_is_well_formed_svg():
    import xml.etree.ElementTree as ET

    favicon_path = Path(__file__).resolve().parent.parent / "webapp" / "static" / "favicon.svg"
    assert favicon_path.exists()
    root = ET.fromstring(favicon_path.read_text())
    assert root.tag.endswith("svg")
