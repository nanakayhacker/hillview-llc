"""Readable error pages for the desktop app.

An unhandled exception used to end in Flask's bare "Internal Server Error" page, which tells the user nothing
and leaves nothing to report. Now the page says what failed, gives the known fix when there is one (missing
or clashing GIS libraries, Windows file locks, long paths), shows the traceback, and appends it to
<data folder>/logs/errors.log so it can be sent on."""
from __future__ import annotations

import datetime as dt
import traceback
from pathlib import Path

from flask import render_template_string, request
from werkzeug.exceptions import InternalServerError

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>FieldCapture -- something went wrong</title>
<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px auto;max-width:1100px;padding:0 16px;color:#222}
h1{color:#b00020;font-size:1.5rem} .box{background:#fff4f4;border:1px solid #f0c2c2;border-radius:8px;padding:12px 16px}
.fix{background:#f3f8ff;border:1px solid #c9dcf5;border-radius:8px;padding:12px 16px;margin-top:12px;white-space:pre-wrap}
pre{background:#111;color:#eee;padding:12px;border-radius:8px;overflow:auto;font-size:12px;max-height:420px}
a.btn,button{display:inline-block;background:#1f5f3f;color:#fff;border:0;border-radius:6px;padding:7px 14px;
text-decoration:none;margin-right:8px;cursor:pointer;font-size:.95rem}</style></head><body>
<h1>Something went wrong on this page</h1>
<div class="box"><b>{{ kind }}</b>: {{ message }}<br><span style="color:#666;font-size:.9rem">{{ method }} {{ path }}</span></div>
{% if fix %}<div class="fix"><b>How to fix it</b>
{{ fix }}</div>{% endif %}
<p><a class="btn" href="javascript:history.back()">&larr; Back</a><a class="btn" href="/">Home</a>
<button onclick="navigator.clipboard.writeText(document.getElementById('tb').innerText)">Copy details</button></p>
<p style="color:#555">The details below were also saved to <code>{{ log_path }}</code>. Nothing you entered was lost: go
back and try again, and send that file (or the copied details) if the problem stays.</p>
<details open><summary>Technical details</summary><pre id="tb">{{ tb }}</pre></details>
</body></html>"""


def _fix_for(text: str) -> str | None:
    try:
        from alluvial_prospectivity.selftest import explain
    except Exception:  # noqa: BLE001 -- the hints are optional
        return None
    out = explain(text)
    return out[len(text):].lstrip(' -') if out != text else None


def register(app, log_dir: Path):
    log_dir = Path(log_dir)

    def _handle(e: InternalServerError):
        orig = getattr(e, 'original_exception', None) or e
        tb = ''.join(traceback.format_exception(type(orig), orig, orig.__traceback__))
        log_path = log_dir / 'errors.log'
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_path, 'a', encoding='utf-8') as fh:
                fh.write(f'\n===== {dt.datetime.now().isoformat(timespec="seconds")} {request.method} {request.path}\n{tb}')
        except OSError:
            pass
        app.logger.error('Unhandled error on %s %s\n%s', request.method, request.path, tb)
        message = str(orig) or type(orig).__name__
        if request.accept_mimetypes.best == 'application/json' or request.path.endswith('.json') \
                or request.path.endswith('/status'):
            return dict(error=f'{type(orig).__name__}: {message}', fix=_fix_for(f'{type(orig).__name__}: {message}')), 500
        return render_template_string(PAGE, kind=type(orig).__name__, message=message, path=request.path,
                                      method=request.method, tb=tb, log_path=str(log_path),
                                      fix=_fix_for(f'{type(orig).__name__}: {message}')), 500

    app.register_error_handler(InternalServerError, _handle)
