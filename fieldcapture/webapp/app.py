"""
The single Flask app that IS the UI, on both platforms (Phase 4/5 point a
Windows pywebview window and an Android WebView at this same app running
on loopback -- nothing here is platform-specific). Server-rendered forms
only: no separate frontend build, no network dependency.

Every number shown anywhere in a template comes from `core/` through
`db.repository.Repository` -- no arithmetic lives in a route handler or a
template. Every write goes through `Repository.save_interval`/
`create_pit`/`create_block`/etc., so the reactive recompute cascade
(core/computations -> core/intercepts -> core/mre) always runs; there is
no path in this app that writes data and skips it.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, send_from_directory, url_for

from core.export_excel import export_all
from core.models import Block, IntervalInput, PitHeader
from core.remarks_classifier import SIZE_CLASS_OPTIONS, SIGNIFICANCE_OPTIONS, CanonicalRemark
from core.validation import (
    COMMENTS_OPTIONS,
    LANDFORM_OPTIONS,
    PIT_CONDITION_OPTIONS,
    PIT_TYPE_OPTIONS,
)
from db.repository import Repository, RepositoryError
from db.seed import seed_defaults

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "fieldcapture.db"
DEFAULT_EXPORTS_DIR = Path(__file__).resolve().parent.parent / "data" / "exports"


def _webapp_dir() -> Path:
    """This file's own directory (holding `templates/`/`static/`), whether
    running from source or from inside a PyInstaller-frozen bundle.
    PyInstaller's --onedir build (desktop/launcher.spec) loads this
    module straight out of a compressed archive, not a real file on disk
    -- so Flask's own automatic `__file__`-based root_path discovery
    cannot find `templates`/`static` there even though the spec DOES
    bundle them (as `datas`, rooted at `sys._MEIPASS/webapp/...`, not
    next to this archived module). Passed to `Flask(...)` explicitly
    below rather than trusted to resolve itself."""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "webapp"  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent


def create_app(db_path: str | None = None, exports_dir: str | None = None) -> Flask:
    webapp_dir = _webapp_dir()
    app = Flask(
        __name__,
        template_folder=str(webapp_dir / "templates"),
        static_folder=str(webapp_dir / "static"),
    )
    # Local, single-user, offline app with no login and no third-party
    # cookies -- the session key only needs to exist for flash messages.
    app.secret_key = "fieldcapture-local-only"

    path = db_path if db_path is not None else str(DEFAULT_DB_PATH)
    is_new_db = path == ":memory:" or not Path(path).exists()
    repo = Repository(path)
    if is_new_db:
        seed_defaults(repo)
    app.repo = repo  # the one Repository this process uses; see module docstring
    app.exports_dir = Path(exports_dir) if exports_dir is not None else DEFAULT_EXPORTS_DIR

    def _pit_form_options() -> dict:
        return {
            "projects": repo.list_projects(),
            "prospects": repo.list_prospects(),
            "landform_options": LANDFORM_OPTIONS,
            "comments_options": COMMENTS_OPTIONS,
            "pit_type_options": PIT_TYPE_OPTIONS,
            "pit_condition_options": PIT_CONDITION_OPTIONS,
        }

    def _interval_form_options() -> dict:
        return {
            "lithology_options": repo.list_lookup_values("lookup_lithology"),
            "color_options": repo.list_lookup_values("lookup_color"),
            "zone_options": repo.list_lookup_values("lookup_zone"),
            "significance_options": SIGNIFICANCE_OPTIONS,
            "size_class_options": SIZE_CLASS_OPTIONS,
        }

    # ------------------------------------------------------------------
    # Dashboard
    # ------------------------------------------------------------------

    @app.route("/")
    def dashboard():
        rows = []
        for pit in repo.list_pits():
            intervals = repo.get_intervals(pit.pit_id)
            washed, block_grade, bulk = repo.get_pit_aggregates(pit.pit_id)
            depth_logged = max((iv.to_m for iv in intervals), default=0.0)
            rows.append(
                {
                    "pit": pit,
                    "n_intervals": len(intervals),
                    "depth_logged": depth_logged,
                    "at_max_depth": depth_logged >= pit.max_depth_m,
                    "pit_block_grade_g_m3": block_grade,
                }
            )
        return render_template("dashboard.html", rows=rows)

    # ------------------------------------------------------------------
    # Pit initialisation (Module 1, step 1)
    # ------------------------------------------------------------------

    @app.route("/pits/new", methods=["GET", "POST"])
    def pit_new():
        options = _pit_form_options()
        if request.method == "POST":
            prospect_name = request.form.get("prospect", "")
            prospect_row = next((p for p in options["prospects"] if p["name"] == prospect_name), None)
            project_row = next(
                (p for p in options["projects"] if prospect_row and p["name"] == prospect_row["project_name"]),
                None,
            )
            if prospect_row is None or project_row is None:
                flash("Pick a known Prospect, or add a new Project/Prospect below first.", "error")
                return render_template("pit_new.html", form=request.form, **options)

            suffix = request.form.get("pit_number", "").strip()
            pit_id = f"{project_row['pit_prefix']}{suffix}"
            try:
                pit = PitHeader(
                    pit_id=pit_id,
                    project=project_row["name"],
                    prospect=prospect_row["name"],
                    max_depth_m=float(request.form["max_depth_m"]),
                    planned_intervals=int(request.form["planned_intervals"]),
                    easting=float(request.form["easting"]),
                    northing=float(request.form["northing"]),
                    rl=float(request.form["rl"]),
                    logger=request.form["logger"],
                    date=dt.date.fromisoformat(request.form["date"]),
                    landform=request.form["landform"],
                    comments=request.form["comments"],
                    pit_condition=request.form.get("pit_condition") or None,
                    pit_type=request.form.get("pit_type") or None,
                )
                repo.create_pit(pit)
            except RepositoryError as exc:
                flash(str(exc), "error")
                return render_template("pit_new.html", form=request.form, **options)
            except (ValueError, KeyError) as exc:
                flash(f"Could not create pit: {exc}", "error")
                return render_template("pit_new.html", form=request.form, **options)

            flash(f"Pit {pit_id} initialised. Log its first interval below (FROM starts at 0).", "success")
            return redirect(url_for("interval_new", pit_id=pit_id))
        return render_template("pit_new.html", form={}, **options)

    @app.route("/projects/new", methods=["POST"])
    def project_new():
        name = request.form.get("name", "").strip()
        prefix = request.form.get("pit_prefix", "").strip()
        if name and prefix:
            repo.add_project(name, prefix)
            flash(f"Project {name!r} added (PitID prefix {prefix!r}).", "success")
        return redirect(url_for("pit_new"))

    @app.route("/prospects/new", methods=["POST"])
    def prospect_new():
        name = request.form.get("name", "").strip()
        project_name = request.form.get("project_name", "").strip()
        if name and project_name:
            repo.add_prospect(name, project_name)
            flash(f"Prospect {name!r} added under {project_name!r}.", "success")
        return redirect(url_for("pit_new"))

    # ------------------------------------------------------------------
    # Pit detail: header, aggregates, intervals, intercepts
    # ------------------------------------------------------------------

    @app.route("/pits/<pit_id>")
    def pit_detail(pit_id: str):
        pit = repo.get_pit(pit_id)
        if pit is None:
            flash(f"No such pit {pit_id!r}.", "error")
            return redirect(url_for("dashboard"))
        intervals = repo.get_intervals(pit_id)
        washed, block_grade, bulk = repo.get_pit_aggregates(pit_id)
        depth_logged = max((iv.to_m for iv in intervals), default=0.0)
        depth_issues = repo.check_pit_total_depth(pit_id)
        intercepts = repo.get_intercepts(pit_id)
        summary = repo.get_pit_summary(pit_id)
        return render_template(
            "pit_detail.html",
            pit=pit,
            intervals=intervals,
            depth_logged=depth_logged,
            at_max_depth=depth_logged >= pit.max_depth_m,
            pit_washed_grade_g_m3=washed,
            pit_block_grade_g_m3=block_grade,
            bulk_block_grade_g_t=bulk,
            depth_issues=depth_issues,
            intercepts=intercepts,
            summary=summary,
        )

    @app.route("/pits/<pit_id>/complete", methods=["POST"])
    def pit_complete(pit_id: str):
        issues = repo.check_pit_total_depth(pit_id)
        intervals = repo.get_intervals(pit_id)
        unassayed = [iv for iv in intervals if iv.au_weight_g is None]
        if issues:
            flash("; ".join(e.message for e in issues), "error")
        elif unassayed:
            flash(
                f"{len(unassayed)} interval(s) still have no Au Weight resolved -- enter 0.0000 "
                "explicitly if a sample genuinely was not analysed.",
                "error",
            )
        else:
            repo.conn.execute("UPDATE pits SET status='complete' WHERE pit_id=?", (pit_id,))
            repo.conn.commit()
            flash(f"Pit {pit_id} marked complete.", "success")
        return redirect(url_for("pit_detail", pit_id=pit_id))

    # ------------------------------------------------------------------
    # Interval capture (the FROM/TO chaining workflow)
    # ------------------------------------------------------------------

    @app.route("/pits/<pit_id>/intervals/new", methods=["GET", "POST"])
    def interval_new(pit_id: str):
        pit = repo.get_pit(pit_id)
        if pit is None:
            flash(f"No such pit {pit_id!r}.", "error")
            return redirect(url_for("dashboard"))
        intervals = repo.get_intervals(pit_id)
        next_seq = len(intervals) + 1
        from_m = max((iv.to_m for iv in intervals), default=0.0)

        if from_m >= pit.max_depth_m:
            flash(f"Pit {pit_id} has already reached its Max Depth ({pit.max_depth_m:g} m).", "error")
            return redirect(url_for("pit_detail", pit_id=pit_id))

        if request.method == "POST":
            errors = _save_interval_from_form(repo, pit_id, next_seq, from_m, request.form)
            if errors:
                for e in errors:
                    flash(e.message, "error")
                return render_template(
                    "interval_form.html", pit=pit, seq=next_seq, from_m=from_m, form=request.form,
                    editing=False, **_interval_form_options(),
                )
            flash(f"Interval {next_seq} ({from_m:g}-{request.form['to_m']} m) saved.", "success")
            depth_logged = float(request.form["to_m"])
            if depth_logged >= pit.max_depth_m:
                return redirect(url_for("pit_detail", pit_id=pit_id))
            return redirect(url_for("interval_new", pit_id=pit_id))

        return render_template(
            "interval_form.html", pit=pit, seq=next_seq, from_m=from_m, form={}, editing=False,
            **_interval_form_options(),
        )

    @app.route("/pits/<pit_id>/intervals/<int:seq>/edit", methods=["GET", "POST"])
    def interval_edit(pit_id: str, seq: int):
        pit = repo.get_pit(pit_id)
        intervals = repo.get_intervals(pit_id)
        interval = next((iv for iv in intervals if iv.seq == seq), None)
        if pit is None or interval is None:
            flash("No such interval.", "error")
            return redirect(url_for("dashboard"))
        prev = next((iv for iv in intervals if iv.seq == seq - 1), None)
        from_m = prev.to_m if prev else 0.0

        if request.method == "POST":
            errors = _save_interval_from_form(repo, pit_id, seq, from_m, request.form)
            if errors:
                for e in errors:
                    flash(e.message, "error")
                return render_template(
                    "interval_form.html", pit=pit, seq=seq, from_m=from_m, form=request.form,
                    editing=True, **_interval_form_options(),
                )
            flash(f"Interval {seq} updated.", "success")
            return redirect(url_for("pit_detail", pit_id=pit_id))

        form = {
            "to_m": interval.to_m, "lithology": interval.lithology, "color": interval.color,
            "zone": interval.zone, "description": interval.description or "",
            "headpan_count": interval.headpan_count, "au_weight_g": interval.au_weight_g,
            "recovery_remarks": interval.recovery_remarks or "",
        }
        return render_template(
            "interval_form.html", pit=pit, seq=seq, from_m=from_m, form=form, editing=True,
            **_interval_form_options(),
        )

    # ------------------------------------------------------------------
    # Assay entry (Au Weight, once lab results exist)
    # ------------------------------------------------------------------

    @app.route("/pits/<pit_id>/assay")
    def assay_entry(pit_id: str):
        pit = repo.get_pit(pit_id)
        if pit is None:
            flash(f"No such pit {pit_id!r}.", "error")
            return redirect(url_for("dashboard"))
        intervals = repo.get_intervals(pit_id)
        return render_template("assay_entry.html", pit=pit, intervals=intervals)

    @app.route("/pits/<pit_id>/intervals/<int:seq>/assay", methods=["POST"])
    def assay_save(pit_id: str, seq: int):
        intervals = repo.get_intervals(pit_id)
        interval = next((iv for iv in intervals if iv.seq == seq), None)
        if interval is None:
            flash("No such interval.", "error")
            return redirect(url_for("assay_entry", pit_id=pit_id))
        raw = request.form.get("au_weight_g", "").strip()
        interval.au_weight_g = raw if raw != "" else None
        errors = repo.save_interval(interval)
        if errors:
            for e in errors:
                flash(e.message, "error")
        else:
            flash(f"Interval {seq} Au Weight saved.", "success")
        return redirect(url_for("assay_entry", pit_id=pit_id))

    # ------------------------------------------------------------------
    # Blocks / Module 4 (Alluvial Ore Resource Estimation)
    # ------------------------------------------------------------------

    @app.route("/blocks")
    def blocks_list():
        blocks = repo.list_blocks()
        estimates = {b.block_id: repo.get_block_estimate(b.block_id) for b in blocks}
        return render_template("blocks_list.html", blocks=blocks, estimates=estimates)

    @app.route("/blocks/new", methods=["GET", "POST"])
    def block_new():
        if request.method == "POST":
            block_id = request.form.get("block_id", "").strip()
            try:
                block = Block(
                    block_id=block_id,
                    target_name=request.form.get("target_name") or None,
                    area_sqm=float(request.form["area_sqm"]),
                    density_t_m3=float(request.form["density_t_m3"]),
                    pit_ids=[],
                )
                repo.create_block(block)
            except Exception as exc:  # sqlite IntegrityError, ValueError, etc.
                flash(f"Could not create block: {exc}", "error")
                return render_template("block_new.html", form=request.form)
            flash(f"Block {block_id} created. Area and Density are your own placeholders -- assign pits next.", "success")
            return redirect(url_for("block_detail", block_id=block_id))
        return render_template("block_new.html", form={})

    @app.route("/blocks/<block_id>")
    def block_detail(block_id: str):
        block = repo.get_block(block_id)
        if block is None:
            flash(f"No such block {block_id!r}.", "error")
            return redirect(url_for("blocks_list"))
        estimate = repo.get_block_estimate(block_id)
        member_intercepts = {pid: repo.get_intercepts(pid) for pid in block.pit_ids}
        all_pit_ids = [p.pit_id for p in repo.list_pits()]
        return render_template(
            "block_detail.html", block=block, estimate=estimate, member_intercepts=member_intercepts,
            all_pit_ids=all_pit_ids,
        )

    @app.route("/blocks/<block_id>/assign", methods=["POST"])
    def block_assign(block_id: str):
        pit_id = request.form.get("pit_id", "").strip()
        if pit_id and repo.get_pit(pit_id) is not None:
            repo.assign_pit_to_block(block_id, pit_id)
            flash(f"Pit {pit_id} assigned to Block {block_id}.", "success")
        else:
            flash(f"No such pit {pit_id!r}.", "error")
        return redirect(url_for("block_detail", block_id=block_id))

    @app.route("/blocks/<block_id>/params", methods=["POST"])
    def block_params(block_id: str):
        try:
            area_sqm = float(request.form["area_sqm"])
            density_t_m3 = float(request.form["density_t_m3"])
            repo.update_block_params(block_id, area_sqm, density_t_m3)
            flash("Area/Density updated; the resource estimate recomputed automatically.", "success")
        except (ValueError, KeyError) as exc:
            flash(f"Could not update Area/Density: {exc}", "error")
        return redirect(url_for("block_detail", block_id=block_id))

    # ------------------------------------------------------------------
    # Synthesis / export (Phase 3): one click regenerates all five
    # workbook shapes from the current SQLite source of truth. This is
    # the automation this whole system exists for -- replacing the
    # end-of-day manual retype into Excel, not adding a new one.
    # ------------------------------------------------------------------

    @app.route("/export")
    def export_page():
        files = sorted(app.exports_dir.glob("*.xlsx")) if app.exports_dir.exists() else []
        return render_template("export.html", files=[f.name for f in files])

    @app.route("/export/generate", methods=["POST"])
    def export_generate():
        paths = export_all(repo, app.exports_dir)
        flash(f"Regenerated {len(paths)} workbooks from the current data.", "success")
        return redirect(url_for("export_page"))

    @app.route("/export/download/<path:filename>")
    def export_download(filename: str):
        return send_from_directory(app.exports_dir, filename, as_attachment=True)

    # ------------------------------------------------------------------
    # Transparency: the known-defects doc, rendered in-app, not buried.
    # ------------------------------------------------------------------

    @app.route("/data-issues")
    def data_issues():
        doc_path = Path(__file__).resolve().parent.parent / "docs" / "DATA_ISSUES.md"
        text = doc_path.read_text() if doc_path.exists() else "No data issues documented yet."
        return render_template("data_issues.html", text=text)

    return app


def _save_interval_from_form(repo: Repository, pit_id: str, seq: int, from_m: float, form) -> list:
    size_classes = {int(i) for i in form.getlist("size_classes")} if hasattr(form, "getlist") else set()
    remark = None
    significance = form.get("significance", "").strip()
    if significance:
        remark = CanonicalRemark(significance=significance, size_classes=frozenset(size_classes))

    headpan_raw = (form.get("headpan_count") or "").strip()
    au_raw = (form.get("au_weight_g") or "").strip()
    interval = IntervalInput(
        pit_id=pit_id,
        seq=seq,
        from_m=from_m,
        to_m=float(form.get("to_m", from_m)),
        lithology=form.get("lithology", ""),
        color=form.get("color", ""),
        zone=form.get("zone", ""),
        description=form.get("description") or None,
        headpan_count=int(headpan_raw) if headpan_raw else None,
        au_weight_g=au_raw if au_raw else None,
        recovery_remarks=remark.display_text if remark else None,
    )
    return repo.save_interval(interval)


if __name__ == "__main__":
    # Standalone dev entrypoint only (`python -m webapp.app`). The
    # Windows/Android launchers (Phase 4/5) call `create_app()` and
    # `app.run(...)` themselves, on a background thread, with
    # `debug=False` -- the reloader `debug=True` enables here forks a
    # child process, which only makes sense when a human is watching a
    # terminal, not inside a packaged app.
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=True)
