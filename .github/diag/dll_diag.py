"""Windows-only diagnosis of 'DLL load failed while importing _base: The filename or extension is too long'.
Runs the built FieldCapture.exe from install folders of increasing path length, and with a foreign GDAL on PATH,
and records which native libraries load (via /alluvial-prospectivity/selftest.json)."""
import json, os, re, shutil, subprocess, sys, threading, time, urllib.request

SRC = sys.argv[1]                       # folder holding FieldCapture.exe
FOREIGN = sys.argv[2] if len(sys.argv) > 2 else ''   # a folder with a foreign gdal*.dll (conda), or ''
OUT = []


def long_dir(base, target_len):
    d = base
    i = 0
    while len(d) < target_len - 12:
        d = os.path.join(d, f'level{i:02d}_' + 'x' * 20)
        i += 1
    pad = target_len - len(d) - 1
    if pad > 0:
        d = os.path.join(d, 'p' * pad)
    return d


def run_exe(app_dir, env_extra, label):
    exe = os.path.join(app_dir, 'FieldCapture.exe')
    env = dict(os.environ); env.update(env_extra); env['FIELDCAPTURE_SKIP_NATIVE_WINDOW'] = '1'
    home = os.path.join(os.environ['RUNNER_TEMP'], 'home_' + re.sub(r'\W', '_', label)); os.makedirs(home, exist_ok=True)
    env['USERPROFILE'] = home; env['HOME'] = home
    rec = dict(label=label, app_dir_len=len(app_dir), exe_len=len(exe))
    try:
        p = subprocess.Popen([exe], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=app_dir)
    except OSError as e:
        rec['launch_error'] = repr(e); OUT.append(rec); print(rec, flush=True); return
    lines = []
    threading.Thread(target=lambda: [lines.append(l) for l in p.stdout], daemon=True).start()
    port = None; t0 = time.time()
    while time.time() - t0 < 60 and port is None and p.poll() is None:
        for l in lines:
            m = re.search(r'Running on http://127\.0\.0\.1:(\d+)', l)
            if m: port = int(m.group(1))
        time.sleep(0.3)
    if port is None:
        rec['no_port'] = ''.join(lines)[-3000:]
    else:
        try:
            st = json.loads(urllib.request.urlopen(f'http://127.0.0.1:{port}/alluvial-prospectivity/selftest.json', timeout=300).read())
            rec['ok'] = st['ok']
            rec['failed'] = {k: v['detail'] for k, v in st['checks'].items() if not v['ok']}
        except Exception as e:
            rec['selftest_error'] = repr(e)
        rec['home'] = urllib.request.urlopen(f'http://127.0.0.1:{port}/alluvial-prospectivity/', timeout=30).status
    p.terminate()
    try: p.wait(10)
    except Exception: p.kill()
    OUT.append(rec); print(json.dumps(rec)[:1500], flush=True)


base = os.path.join(os.environ['RUNNER_TEMP'], 'L')
for n in (60, 140, 160, 175, 182, 190, 200):
    d = long_dir(base, n)
    if not os.path.exists('\\\\?\\' + d):
        shutil.copytree(SRC, '\\\\?\\' + d)
    run_exe(d, {}, f'path{n}')

short = long_dir(base, 60)
if FOREIGN:
    run_exe(short, {'PATH': FOREIGN + os.pathsep + os.environ['PATH']}, 'foreign_gdal_on_PATH')
    env = {'PATH': FOREIGN + os.pathsep + os.environ['PATH']}
    root = os.path.dirname(os.path.dirname(FOREIGN))
    for k, v in (('GDAL_DATA', os.path.join(root, 'Library', 'share', 'gdal')),
                 ('PROJ_LIB', os.path.join(root, 'Library', 'share', 'proj')),
                 ('PROJ_DATA', os.path.join(root, 'Library', 'share', 'proj')),
                 ('GDAL_DRIVER_PATH', os.path.join(root, 'Library', 'lib', 'gdalplugins'))):
        env[k] = v
    run_exe(short, env, 'foreign_gdal_on_PATH_plus_env')
json.dump(OUT, open(os.path.join(os.environ['RUNNER_TEMP'], 'diag.json'), 'w'), indent=1)
