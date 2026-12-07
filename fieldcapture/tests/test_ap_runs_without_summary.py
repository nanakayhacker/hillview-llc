"""Re-opening the app after a successful run and starting another one used to crash the runs page:
UndefinedError: 'dict object' has no attribute 'pr_auc'. Any run without a summary (queued, running, failed,
cancelled, or interrupted because the app was closed) made the ap_num filter raise."""
import pytest

pytest.importorskip("sklearn")

from webapp.app import create_app  # noqa: E402

DONE = dict(winner="ens:all", winner_label="Ensemble (all)", metric="PR-AUC", pr_auc=0.81, roc_auc=0.9,
            capture10=0.55, candidates=12, targets=7, bundle="x.zip", minutes=3.2, epsg=32621, algorithm="RF")


# the hard-rock module is the same blueprint mounted again: every fix must hold there too
MODULES = pytest.mark.parametrize("prefix,ext", [("/alluvial-prospectivity", "alluvial_prospectivity"),
                                                 ("/hardrock-prospectivity", "hardrock_prospectivity")])


def _app(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "e"), layers_dir=str(tmp_path / "gis_layers"))
    app.testing = True
    return app


@MODULES
def test_runs_page_lists_finished_and_unfinished_runs(tmp_path, prefix, ext):
    app = _app(tmp_path)
    c = app.test_client()
    pid = c.post(f"{prefix}/projects", data={"name": "Albedo Project"}).headers["Location"].split("/p/")[1].split("/")[0]
    store = app.extensions[ext]["store"]
    p = store.get(pid)
    rids = {}
    for status in ("done", "running", "queued", "failed", "cancelled", "interrupted"):
        r = store.new_run(p)
        kw = dict(status=status)
        if status == "done":
            kw["summary"] = DONE
        if status == "failed":
            kw["error"] = "boom"
        if status == "done":
            # a summary written by an older version, without some of today's keys
            kw["summary"] = {k: v for k, v in DONE.items() if k not in ("capture10", "algorithm")}
        store.update_run(pid, r["id"], **kw)
        rids[status] = r["id"]
    # one with a NaN metric and one with no progress recorded
    r = store.new_run(p)
    store.update_run(pid, r["id"], status="done", summary=dict(DONE, roc_auc=float("nan")))
    r2 = store.new_run(p)
    store.update_run(pid, r2["id"], status="running", progress=None)

    page = c.get(f"{prefix}/p/{pid}/runs")
    assert page.status_code == 200, page.get_data(as_text=True)[:2000]
    body = page.get_data(as_text=True)
    assert "0.810" in body and "interrupted" in body
    for rid in rids.values():
        assert c.get(f"{prefix}/p/{pid}/runs/{rid}").status_code == 200
        assert c.get(f"{prefix}/p/{pid}/runs/{rid}/status").status_code == 200


@MODULES
def test_reopening_the_app_marks_the_unfinished_run_and_the_runs_page_still_opens(tmp_path, prefix, ext):
    app = _app(tmp_path)
    c = app.test_client()
    pid = c.post(f"{prefix}/projects", data={"name": "Albedo Project"}).headers["Location"].split("/p/")[1].split("/")[0]
    store = app.extensions[ext]["store"]
    done = store.new_run(store.get(pid))
    store.update_run(pid, done["id"], status="done", summary=DONE)
    running = store.new_run(store.get(pid))
    store.update_run(pid, running["id"], status="running", progress=0.4, stage="Nested spatial cross-validation")

    app2 = _app(tmp_path)  # the app is closed and opened again on the same data folder
    c2 = app2.test_client()
    assert app2.extensions[ext]["store"].get_run(pid, running["id"])["status"] == "interrupted"
    r = c2.get(f"{prefix}/p/{pid}/runs")
    assert r.status_code == 200
    assert c2.get(f"{prefix}/p/{pid}/runs/{running['id']}").status_code == 200
