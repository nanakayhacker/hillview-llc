"""
Registers `icon(name, size=20, css_class="")` as a Jinja global (see
`create_app` in webapp/app.py) so every template draws one of the icons
defined once in `webapp/templates/_icon_sprite.html` with
`{{ icon('pit') }}`, instead of hand-writing `<svg><use>` in two dozen
places. `ICON_NAMES` is the single source of truth for which names
exist -- tests/test_icons.py cross-checks it against the sprite
template's own `id="icon-..."` symbols both ways, so a typo'd name in a
template (which would otherwise just silently render nothing) or a
sprite entry nothing references can't drift apart unnoticed.
"""
from __future__ import annotations

from markupsafe import Markup

ICON_NAMES: frozenset[str] = frozenset({
    "pit", "pit-new", "clipboard", "upload", "folder", "layers", "cube",
    "target", "download", "map", "strata", "compass", "bar-chart",
    "drill", "alert", "edit", "ruler", "flask", "assistant",
})


def icon(name: str, size: int = 20, css_class: str = "") -> Markup:
    if name not in ICON_NAMES:
        raise ValueError(
            f"unknown icon {name!r} -- add it to ICON_NAMES in webapp/icons.py "
            "and define a matching <symbol id=\"icon-...\"> in "
            "webapp/templates/_icon_sprite.html"
        )
    classes = f"icon {css_class}".strip()
    return Markup(
        f'<svg class="{classes}" width="{size}" height="{size}" aria-hidden="true">'
        f'<use href="#icon-{name}"></use></svg>'
    )
