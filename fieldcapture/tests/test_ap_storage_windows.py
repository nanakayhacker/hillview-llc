"""The run page polls run.json about once a second while the run thread rewrites it. On Windows a replace onto
an open file, or an open during a replace, raises PermissionError -- which surfaced as "Internal Server Error"
when a prospectivity run was started. This hammers the same pattern (and runs on the Windows CI)."""
import threading
import time

from alluvial_prospectivity.storage import Store, read_json, write_json


def test_concurrent_run_json_updates_and_reads(tmp_path):
    store = Store(tmp_path)
    proj = store.create_project('Albedo Project')
    run = store.new_run(proj)
    pid, rid = proj['id'], run['id']
    errors = []
    stop = time.time() + 3.0

    def writer(k):
        i = 0
        while time.time() < stop:
            try:
                store.update_run(pid, rid, progress=i / 1000, stage=f'stage {k}-{i}')
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
            i += 1

    def reader():
        while time.time() < stop:
            try:
                r = store.get_run(pid, rid)
                assert r['id'] == rid
                store.get(pid)
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

    threads = [threading.Thread(target=writer, args=(k,)) for k in range(2)] + \
              [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[:5]
    assert not list((tmp_path).rglob('*.tmp')), 'temporary files were left behind'


def test_json_roundtrip_unicode_and_corrupt_file(tmp_path):
    p = tmp_path / 'x.json'
    write_json(p, {'name': 'Ré-Évaluation ≥ 0.8 g/m³ — 金'})
    assert read_json(p)['name'].endswith('金')
    p.write_bytes(b'{"half": ')
    assert read_json(p, default={'d': 1}) == {'d': 1}
    assert read_json(tmp_path / 'missing.json', default=None) is None


def test_unhandled_error_shows_readable_page_and_log(tmp_path):
    from webapp.app import create_app

    app = create_app(':memory:', exports_dir=str(tmp_path / 'exp'), layers_dir=str(tmp_path / 'layers'))

    @app.route('/boom-test')
    def boom():
        raise PermissionError(13, 'Access is denied', 'run.json')

    with app.test_client() as c:
        r = c.get('/boom-test')
    assert r.status_code == 500
    body = r.get_data(as_text=True)
    assert 'Something went wrong' in body and 'PermissionError' in body and 'anti-virus' in body
    log = tmp_path / 'logs' / 'errors.log'
    assert log.exists() and 'PermissionError' in log.read_text(encoding='utf-8')
