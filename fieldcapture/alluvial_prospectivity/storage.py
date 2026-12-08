"""Project storage: plain folders and JSON files under the module's data directory.

<data_dir>/projects/<pid>/project.json        name, description, layers, parameters
<data_dir>/projects/<pid>/layers/<lid>/       the upload exactly as received (never modified) + its extraction
<data_dir>/projects/<pid>/runs/<rid>/         run.json, log.txt, work/, outputs/, web/
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from . import catalog

_LOCK = threading.RLock()


def _now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def slugify(name: str) -> str:
    s = re.sub(r'[^A-Za-z0-9]+', '-', name).strip('-').lower()
    return (s or 'project')[:40]


# On Windows a file cannot be replaced while another thread has it open, nor opened while a replace onto it is in
# progress, and anti-virus scanners briefly open every new file: os.replace and open then fail with PermissionError
# (WinError 5 or 32). The run page reads run.json about once a second while the run thread rewrites it, so without
# this the page failed with "Internal Server Error". Reads and writes therefore share one lock and retry briefly.
_RETRY_DELAYS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5)


def _retry(fn):
    for delay in _RETRY_DELAYS:
        try:
            return fn()
        except PermissionError:
            time.sleep(delay)
    return fn()


def write_json(path: Path, obj):
    path = Path(path)
    data = json.dumps(obj, indent=1, default=str)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    with _LOCK:
        _retry(lambda: tmp.write_text(data, encoding='utf-8'))
        try:
            _retry(lambda: os.replace(tmp, path))
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def read_json(path: Path, default=None):
    path = Path(path)
    for attempt in range(3):
        try:
            with _LOCK:
                text = _retry(lambda: path.read_text(encoding='utf-8'))
            return json.loads(text)
        except FileNotFoundError:
            return default
        except (json.JSONDecodeError, UnicodeDecodeError):
            # a half-written file from an older version or a crash: try again, then give up quietly
            if attempt == 2:
                return default
            time.sleep(0.1)
    return default


class Store:
    def __init__(self, root: str | Path, mode: str = 'alluvial'):
        self.root = Path(root)
        self.mode = mode
        (self.root / 'projects').mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ projects
    def pdir(self, pid: str) -> Path:
        if not re.fullmatch(r'[a-z0-9-]+-[0-9a-f]{6}', pid or ''):
            raise KeyError(pid)
        return self.root / 'projects' / pid

    def list_projects(self) -> list[dict]:
        out = []
        for p in sorted((self.root / 'projects').glob('*/project.json')):
            j = read_json(p)
            if j:
                j['n_runs'] = len(list((p.parent / 'runs').glob('*/run.json')))
                out.append(j)
        return sorted(out, key=lambda j: j.get('created', ''), reverse=True)

    def create_project(self, name: str, description: str = '', host_project: str = '') -> dict:
        pid = f'{slugify(name)}-{uuid.uuid4().hex[:6]}'
        d = self.root / 'projects' / pid
        (d / 'layers').mkdir(parents=True); (d / 'runs').mkdir()
        proj = dict(id=pid, name=name.strip() or pid, description=description.strip(), host_project=host_project,
                    created=_now(), updated=_now(), layers=[], params=catalog.default_params(self.mode), preset='Standard',
                    mode=self.mode)
        write_json(d / 'project.json', proj)
        return proj

    def get(self, pid: str) -> dict:
        j = read_json(self.pdir(pid) / 'project.json')
        if j is None:
            raise KeyError(pid)
        j.setdefault('mode', self.mode)
        prm = j.get('params') or {}
        if 'search_minutes' not in prm and prm.get('workers') == 2:
            # saved before workers had an automatic setting: 2 was only the old default, so use every core now
            prm['workers'] = 0
        return j

    def save(self, proj: dict):
        with _LOCK:
            proj['updated'] = _now()
            write_json(self.pdir(proj['id']) / 'project.json', proj)

    def delete_project(self, pid: str):
        shutil.rmtree(self.pdir(pid), ignore_errors=True)

    # ------------------------------------------------------------------ layers
    def new_layer_dir(self, pid: str) -> tuple[str, Path]:
        lid = uuid.uuid4().hex[:8]
        d = self.pdir(pid) / 'layers' / lid
        d.mkdir(parents=True)
        return lid, d

    def layer(self, proj: dict, lid: str) -> dict:
        for l in proj['layers']:
            if l['id'] == lid:
                return l
        raise KeyError(lid)

    def remove_layer(self, proj: dict, lid: str):
        proj['layers'] = [l for l in proj['layers'] if l['id'] != lid]
        shutil.rmtree(self.pdir(proj['id']) / 'layers' / lid, ignore_errors=True)
        self.save(proj)

    # ------------------------------------------------------------------ runs
    def runs(self, pid: str) -> list[dict]:
        out = []
        for p in (self.pdir(pid) / 'runs').glob('*/run.json'):
            j = read_json(p)
            if j:
                out.append(j)
        return sorted(out, key=lambda j: j.get('created', ''), reverse=True)

    def rdir(self, pid: str, rid: str) -> Path:
        if not re.fullmatch(r'r[0-9]{8}-[0-9]{6}-[0-9a-f]{4}', rid or ''):
            raise KeyError(rid)
        return self.pdir(pid) / 'runs' / rid

    def new_run(self, proj: dict) -> dict:
        rid = time.strftime('r%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:4]
        d = self.pdir(proj['id']) / 'runs' / rid
        for sub in ('work', 'outputs', 'web'):
            (d / sub).mkdir(parents=True)
        run = dict(id=rid, project=proj['id'], created=_now(), status='queued', progress=0.0, stage='Queued',
                   stages=[], params=proj['params'], layers=proj['layers'], preset=proj.get('preset'),
                   error=None, finished=None, summary=None)
        write_json(d / 'run.json', run)
        return run

    def get_run(self, pid: str, rid: str) -> dict:
        j = read_json(self.rdir(pid, rid) / 'run.json')
        if j is None:
            raise KeyError(rid)
        return j

    def update_run(self, pid: str, rid: str, **kw) -> dict:
        with _LOCK:
            p = self.rdir(pid, rid) / 'run.json'
            j = read_json(p, {})
            j.update(kw)
            write_json(p, j)
            return j

    def delete_run(self, pid: str, rid: str):
        shutil.rmtree(self.rdir(pid, rid), ignore_errors=True)

    def mark_interrupted(self):
        """Runs left 'running' by a previous session (the app was closed) are marked as interrupted."""
        for p in (self.root / 'projects').glob('*/runs/*/run.json'):
            j = read_json(p)
            if j and j.get('status') in ('running', 'queued'):
                j['status'] = 'interrupted'; j['error'] = 'The application closed while this run was in progress.'
                write_json(p, j)
