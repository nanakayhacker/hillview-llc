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

import csv
import datetime as dt
import io
import json
import os
import sys
import uuid
import zipfile
from pathlib import Path

from flask import Flask, Response, flash, redirect, render_template, request, send_from_directory, url_for

from core.ai_assistant import (
    AI_MODEL_CHOICES,
    TOOL_REGISTRY,
    AnthropicApiError,
    ai_assistant_enabled,
    extract_text,
    run_conversation_turn,
)
from core.bulk_import import parse_and_import_workbook
from core.data_health import compute_project_data_health
from core.pit_comparison import build_pit_comparison, build_pit_comparison_figure
from core.dashboard import render_dashboard_fragments
from core.drillhole_3d import COLOR_BY_CHOICES as DRILLHOLE_3D_COLOR_BY_CHOICES
from core.drillhole_3d import build_drillhole_3d, drillhole_kpis
from core.geomodel_3d import (
    BLOCK_MODEL_COLOR_BY_CHOICES,
    add_wireframe_to_figure,
    build_block_model_figure,
    build_ore_zone_wireframe,
)
from core.export_excel import export_all
from core.filtering import SHAPE_KINDS, AnalyticsFilter, filter_pits
from core.gis import (
    GisError,
    KNOWN_PROJECT_EPSG,
    detect_epsg_for_project,
    epsg_to_utm_zone,
    inspect_raster_file,
    inspect_vector_file,
    utm_to_wgs84,
)
from core.log_parser import LogParseError, parse_raw_pit_log
from core.mapping import (
    DEFAULT_GRADE_BREAKS_G_M3,
    GRADE_CLASS_COLORS,
    generate_pit_grade_map,
    generate_resource_map,
    generate_target_resource_map,
    pick_layer_symbology,
    PURPOSE_OUTLINE_COLORS,
)
from core.models import Block, CountryGeologyLayer, GisLayer, IntervalInput, MreTarget, PitHeader
from core.mre_geospatial import (
    BLOCK_SIZE_M_RANGE,
    DILUTION_PCT_RANGE,
    GA_GENERATIONS_RANGE,
    GA_POPULATION_SIZE_RANGE,
    MAX_SEARCH_RADIUS_M_RANGE,
    SPECIFIC_GRAVITY_RANGE,
    VARIOGRAM_MODEL_CHOICES,
    build_target_shells,
    estimate_target,
    export_target_blocks_shapefile,
    export_target_shells_shapefile,
    pits_in_boundary,
    validate_block_size_m,
    validate_dilution_pct,
    validate_ga_config,
    validate_max_search_radius_m,
    validate_specific_gravity,
    validate_variogram_model_choice,
)
from core.mre_report import generate_target_docx, generate_target_pdf, generate_target_xlsx
from core.project_setup import (
    DATA_CAPTURE_ELIGIBLE_STAGES,
    TENEMENT_STAGE_COLORS,
    TENEMENT_STAGE_LABELS,
    TENEMENT_STAGES,
    normalize_country,
    suggest_project_code,
    validate_country,
    validate_project_code,
)
from core.remarks_classifier import SIZE_CLASS_OPTIONS, SIGNIFICANCE_OPTIONS, CanonicalRemark
from core.time_series import (
    GRANULARITIES,
    GRANULARITY_LABELS,
    METRIC_LABELS,
    NEXT_FINER,
    aggregate_by_period,
    build_pivot_table,
    compare_consecutive_periods,
    current_period_comparison,
    period_bounds,
)
from core.validation import (
    COMMENTS_OPTIONS,
    LANDFORM_OPTIONS,
    PIT_CONDITION_OPTIONS,
    PIT_TYPE_OPTIONS,
)
from db.repository import Repository, RepositoryError
from db.seed import seed_defaults
from webapp.icons import icon

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "fieldcapture.db"
DEFAULT_EXPORTS_DIR = Path(__file__).resolve().parent.parent / "data" / "exports"
# Module 6 (GIS mapping, Desktop-only -- see docs/GIS_MAPPING.md): uploaded
# vector/raster files are kept here exactly as uploaded; generated map
# images live alongside the Excel exports, under their own subfolder.
DEFAULT_LAYERS_DIR = Path(__file__).resolve().parent.parent / "data" / "gis_layers"

# The 3D Drillhole page's own safe default -- see its route's own
# comment on the real "whole tab freezes, nav becomes unclickable" bug
# this guards against.
DRILLHOLE_3D_DEFAULT_PIT_LIMIT = 150
# The 3D block-model page's own equivalent cap, same reasoning: a real
# target can have hundreds of kriged blocks (each one its own 8-vertex/
# 12-face cuboid), and rendering all of them into one WebGL scene the
# instant the page loads risks the exact same frozen-tab, unclickable-
# nav bug DRILLHOLE_3D_DEFAULT_PIT_LIMIT already guards against there.
BLOCK_MODEL_3D_DEFAULT_BLOCK_LIMIT = 30000


def _import_error_message(feature: str, exc: Exception) -> str:
    """The one message every geopandas-dependent route's `except
    ImportError` handler shows. Android genuinely never installs this
    stack (requirements-android.txt deliberately excludes geopandas/
    rasterio/etc., see docs/GIS_MAPPING.md) -- but the exact same
    `ImportError` can also mean a real Desktop PACKAGING bug: reproduced
    directly, a real Windows build whose PyInstaller spec hadn't fully
    bundled pyogrio/rasterio's own native GDAL/PROJ dependencies raised
    this on Windows, where it is never an expected limitation.
    `FIELDCAPTURE_PLATFORM` (set to "android" only by the Android
    launcher, android/.../server_boot.py; unset on Desktop) is what
    tells the two apart, so a real Desktop bug is never silently
    mislabelled as "this is Android's own limitation" -- which would
    send a geologist looking in exactly the wrong place for it."""
    if os.environ.get("FIELDCAPTURE_PLATFORM") == "android":
        return f"{feature} needs the Desktop app -- this feature isn't available on Android."
    return (
        f"{feature} failed to load its geospatial libraries on this Desktop build "
        f"({exc.__class__.__name__}: {exc}) -- this is a packaging bug, not an expected "
        "limitation. Please report this error, including the exact text above."
    )


def _parse_analytics_filter(
    date_from: dt.date | None, date_to: dt.date | None, source=None
) -> tuple[AnalyticsFilter, str | None]:
    """Shared by analytics_page/analytics_export_csv/analytics_save_filter
    -- the same whitelist-and-silently-fall-back style this app's other
    query-string-driven toggles already use, except for grade_min/
    grade_max, where a malformed value is reported back as a flash
    message rather than silently ignored (a geologist who mistypes a
    grade bound should see that it didn't apply, not quietly get the
    unfiltered chart set with no explanation).

    `source` defaults to `request.args` (the page's own query string);
    `analytics_save_filter` passes `request.form` instead, since "save
    the filter I'm currently looking at" is a POST carrying the exact
    same shape/grade_min/grade_max encoding as hidden fields, not a new
    one.

    The query string carries shape_kind and shape_id combined into one
    `shape=<kind>:<id>` value (e.g. `block:B1`, `gis_layer:3`, `none:`)
    rather than two separate params -- `core.filtering.AnalyticsFilter`
    itself still keeps them as two clean fields; this is purely the web
    layer's own encoding, letting the template offer ONE auto-submitting
    select for "which shape to scope to", the same one-control-one-concept
    pattern every other filter on this page already follows."""
    source = source if source is not None else request.args
    raw_shape = source.get("shape", "none:")
    shape_kind, _, shape_id = raw_shape.partition(":")
    if shape_kind not in SHAPE_KINDS:
        shape_kind = "none"
    shape_id = shape_id or None
    if shape_kind == "none":
        shape_id = None

    error = None
    grade_min = grade_max = None
    raw_min, raw_max = source.get("grade_min"), source.get("grade_max")
    try:
        if raw_min:
            grade_min = float(raw_min)
    except ValueError:
        error = f"Ignored an invalid minimum grade {raw_min!r}."
    try:
        if raw_max:
            grade_max = float(raw_max)
    except ValueError:
        error = f"Ignored an invalid maximum grade {raw_max!r}."

    f = AnalyticsFilter(
        date_from=date_from, date_to=date_to, shape_kind=shape_kind, shape_id=shape_id,
        grade_min=grade_min, grade_max=grade_max,
    )
    return f, error


_VECTOR_GLOB_PRIORITY: tuple[str, ...] = ("*.shp", "*.tab", "*.mif")


def _find_extracted_vector_file(extract_dir: Path) -> Path:
    """Finds the one vector file a zipped upload actually contains, in
    priority order: an ESRI shapefile's own `.shp` first (the original,
    still most common case), else a MapInfo native `.tab` bundle, else
    a MapInfo plain-text `.mif` (its companion `.mid` is expected right
    alongside it in the same zip -- GDAL's "MapInfo File" driver reads
    it automatically when both land in the same directory, exactly
    like `.shp`'s own `.shx`/`.dbf`/`.prj` siblings). Confirmed directly
    that `core.gis.inspect_vector_file` already reads both `.tab` and
    `.mif` correctly via GDAL's own MapInfo driver with no changes
    needed there -- this is the one real gap: this route used to look
    for `*.shp` only, so a zipped MapInfo file (no `.shp` inside at
    all) was wrongly rejected as "the uploaded zip has no .shp file in
    it" even though it was perfectly readable. Raises GisError, the one
    exception type every upload route already handles, if none of the
    three are present."""
    for pattern in _VECTOR_GLOB_PRIORITY:
        matches = list(extract_dir.glob(pattern))
        if matches:
            return matches[0]
    raise GisError(
        "the uploaded zip has no .shp, .tab or .mif file in it -- zip a shapefile "
        "(.shp/.shx/.dbf/.prj), a MapInfo TAB bundle (.tab/.dat/.map/.id), or a MapInfo "
        "MIF/MID pair (.mif/.mid) together and try again"
    )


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


def _run_summary(run_info: dict | None) -> str:
    """One line for the estimate flash message: variogram source and the block-vs-composite mean check."""
    if not run_info:
        return "regular blocks, no sub-blocking"
    v = run_info.get("variogram") or {}
    src = "saved live variogram" if v.get("source") == "live" else "automatic variogram fit"
    diff = run_info.get("mean_difference_pct")
    tail = f"; block mean {diff:+.1f}% vs declustered composites" if isinstance(diff, (int, float)) else ""
    return f"regular {run_info.get('settings', {}).get('block_height_m', '?')} m blocks, {src}{tail}"


def create_app(db_path: str | None = None, exports_dir: str | None = None, layers_dir: str | None = None) -> Flask:
    webapp_dir = _webapp_dir()
    app = Flask(
        __name__,
        template_folder=str(webapp_dir / "templates"),
        static_folder=str(webapp_dir / "static"),
    )
    # Local, single-user, offline app with no login and no third-party
    # cookies -- the session key only needs to exist for flash messages.
    app.secret_key = "fieldcapture-local-only"
    app.jinja_env.globals["icon"] = icon

    path = db_path if db_path is not None else str(DEFAULT_DB_PATH)
    is_new_db = path == ":memory:" or not Path(path).exists()
    repo = Repository(path)
    if is_new_db:
        seed_defaults(repo)
    app.repo = repo  # the one Repository this process uses; see module docstring
    app.exports_dir = Path(exports_dir) if exports_dir is not None else DEFAULT_EXPORTS_DIR
    app.layers_dir = Path(layers_dir) if layers_dir is not None else DEFAULT_LAYERS_DIR

    def _data_capture_eligible_project_names() -> set[str]:
        """A project with an explicit tenement_stage outside
        DATA_CAPTURE_ELIGIBLE_STAGES (still jurisdictional/legal/
        negotiation) is not yet eligible for pit data capture, per the
        user's own explicit rule. A project with NO stage set at all
        (NULL -- every project created before this module existed, e.g.
        the two seeded real projects) stays eligible, so nothing already
        in the field is retroactively locked out."""
        return {
            p["name"] for p in repo.list_projects()
            if p["tenement_stage"] is None or p["tenement_stage"] in DATA_CAPTURE_ELIGIBLE_STAGES
        }

    def _pit_form_options() -> dict:
        eligible = _data_capture_eligible_project_names()
        all_projects = repo.list_projects()
        return {
            "projects": all_projects,
            "prospects": [p for p in repo.list_prospects() if p["project_name"] in eligible],
            # So the Pit module's own selector can show which company a
            # project belongs to, not just the project name -- the
            # Projects module and the Pit module read from the exact
            # same `projects` table, so this is always in sync with
            # whatever was just initialised there, with no separate
            # refresh step.
            "project_company_by_name": {p["name"]: p["company"] for p in all_projects},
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

    # ------------------------------------------------------------------
    # Free-text field-log ingestion: paste a geologist's raw notes
    # (core/log_parser.py) instead of retyping every interval by hand.
    # ------------------------------------------------------------------

    @app.route("/pits/paste", methods=["GET", "POST"])
    def pit_paste():
        options = _pit_form_options()
        if request.method != "POST":
            return render_template("pit_paste.html", form={}, **options)

        prospect_name = request.form.get("prospect", "")
        prospect_row = next((p for p in options["prospects"] if p["name"] == prospect_name), None)
        project_row = next(
            (p for p in options["projects"] if prospect_row and p["name"] == prospect_row["project_name"]), None
        )
        if prospect_row is None or project_row is None:
            flash("Pick a known Prospect, or add a new Project/Prospect first.", "error")
            return render_template("pit_paste.html", form=request.form, **options)

        raw_text = request.form.get("raw_text", "")
        try:
            parsed = parse_raw_pit_log(raw_text)
        except LogParseError as exc:
            flash(f"Could not parse that text: {exc}", "error")
            return render_template("pit_paste.html", form=request.form, **options)

        if not parsed.pit_id.upper().startswith(project_row["pit_prefix"].upper()):
            flash(
                f"Heads up: the pasted Pit ID {parsed.pit_id!r} doesn't start with "
                f"{project_row['name']!r}'s own code {project_row['pit_prefix']!r} -- double check the Prospect "
                "you picked. Saved anyway, using the Pit ID exactly as pasted.",
                "error",
            )

        try:
            pit = PitHeader(
                pit_id=parsed.pit_id, project=project_row["name"], prospect=prospect_row["name"],
                max_depth_m=parsed.intervals[-1].to_m if parsed.intervals else 0.0,
                planned_intervals=len(parsed.intervals),
                easting=parsed.easting, northing=parsed.northing, rl=parsed.rl if parsed.rl is not None else 0.0,
                logger=request.form["logger"], date=dt.date.fromisoformat(request.form["date"]),
                landform=request.form["landform"], comments=request.form["comments"],
            )
            repo.create_pit(pit)
        except RepositoryError as exc:
            flash(str(exc), "error")
            return render_template("pit_paste.html", form=request.form, **options)
        except (ValueError, KeyError) as exc:
            flash(f"Could not create pit: {exc}", "error")
            return render_template("pit_paste.html", form=request.form, **options)

        warnings = list(parsed.warnings)
        if parsed.rl is None:
            warnings.append(f"RL was not in the pasted text -- edit {pit.pit_id} to set it.")

        saved = 0
        for iv in parsed.intervals:
            if iv.lithology is None or iv.zone is None:
                warnings.append(
                    f"Stopped auto-saving at interval {iv.from_m:g}-{iv.to_m:g} m: its lithology/zone "
                    f"couldn't be inferred from {iv.description!r} -- add it (and anything after it) manually."
                )
                break
            color = iv.color
            if color is None:
                repo.add_lookup_value("lookup_color", "UNKNOWN")
                color = "UNKNOWN"
                warnings.append(f"Interval {iv.from_m:g}-{iv.to_m:g} m: color could not be inferred -- set it manually.")
            repo.save_interval(
                IntervalInput(
                    pit_id=pit.pit_id, seq=iv.seq, from_m=iv.from_m, to_m=iv.to_m,
                    lithology=iv.lithology, color=color, zone=iv.zone, description=iv.description,
                    headpan_count=iv.headpan_count, au_weight_g=None,
                    recovery_remarks=iv.recovery_remarks_canonical_id,
                )
            )
            saved += 1

        flash(f"Pit {pit.pit_id} created from pasted log: {saved} of {len(parsed.intervals)} interval(s) saved.", "success")
        for w in warnings:
            flash(w, "error")
        return redirect(url_for("pit_detail", pit_id=pit.pit_id))

    # ------------------------------------------------------------------
    # Bulk pit data upload -- a reusable, web-UI-driven generalisation
    # of the one-off historical import scripts (scripts/import_*_
    # historical.py). See core/bulk_import.py's own module docstring for
    # the full design: company/project specified explicitly (never
    # inferred from the uploaded sheet's own, typo-prone Project/
    # Prospect columns), idempotent re-upload for an ongoing field
    # campaign, and the Au Weight 0.0025 g synthetic-placeholder rule.
    # ------------------------------------------------------------------

    def _project_pit_counts() -> dict[str, int]:
        counts: dict[str, int] = {}
        for p in repo.list_pits():
            counts[p.project] = counts.get(p.project, 0) + 1
        return counts

    @app.route("/bulk-import", methods=["GET", "POST"])
    def bulk_import_page():
        if request.method != "POST":
            return render_template(
                "bulk_import.html", form={}, projects=[r["name"] for r in repo.list_projects()],
                pit_counts=_project_pit_counts(),
            )

        project_name = request.form.get("project_name", "").strip()
        company = request.form.get("company", "").strip() or None
        country = request.form.get("country", "").strip() or None
        pit_prefix = request.form.get("pit_prefix", "").strip().upper() or None
        upload = request.files.get("file")

        if not project_name:
            flash("A project name is required.", "error")
            return redirect(url_for("bulk_import_page"))
        if not upload or not upload.filename:
            flash("No file selected.", "error")
            return redirect(url_for("bulk_import_page"))
        if Path(upload.filename).suffix.lower() not in (".xlsx", ".xlsm"):
            flash(f"Unsupported file type {upload.filename!r} -- upload an Excel workbook (.xlsx).", "error")
            return redirect(url_for("bulk_import_page"))

        upload_dir = app.exports_dir / "_bulk_import_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_path = upload_dir / f"{uuid.uuid4().hex[:8]}_{upload.filename}"
        upload.save(saved_path)

        try:
            report = parse_and_import_workbook(
                repo, saved_path, project_name=project_name, company=company, country=country, pit_prefix=pit_prefix,
            )
        except Exception as exc:  # workbook read failures (corrupt file, wrong shape) must never 500 this route
            flash(f"Could not import that workbook: {exc}", "error")
            return redirect(url_for("bulk_import_page"))

        if report.project_error:
            flash(f"Not imported: {report.project_error}", "error")
            return redirect(url_for("bulk_import_page"))

        flash(
            f"{project_name!r}: {report.pits_created} pit(s) created, {report.pits_updated} pit(s) updated, "
            f"{report.total_intervals_imported} interval(s) imported, {report.total_au_weight_autofilled} Au Weight "
            "value(s) auto-filled with the 0.0025 g placeholder (see docs/BULK_PIT_DATA_IMPORT.md).",
            "success",
        )
        if report.total_intervals_rejected:
            flash(f"{report.total_intervals_rejected} interval(s) were rejected by validation -- see the report below.", "error")
        return render_template("bulk_import_result.html", report=report, project_name=project_name)

    @app.route("/bulk-import/delete", methods=["POST"])
    def bulk_import_delete():
        """Deletes every pit this (or any other) upload put under one
        project -- the undo button for a bulk import, per the user's
        own explicit request. Requires typing the exact project name
        back as a confirmation (the same "measure twice" pattern this
        app already uses for an equally destructive action), since this
        can remove a real field campaign's worth of data in one click
        and `Repository.delete_project_pits` has no further undo of its
        own."""
        project_name = request.form.get("project_name", "").strip()
        confirm_name = request.form.get("confirm_name", "").strip()
        if not project_name:
            flash("No project selected.", "error")
            return redirect(url_for("bulk_import_page"))
        if confirm_name != project_name:
            flash(f"Not deleted: typed confirmation {confirm_name!r} did not match {project_name!r} exactly.", "error")
            return redirect(url_for("bulk_import_page"))
        deleted = repo.delete_project_pits(project_name)
        if deleted:
            flash(f"Deleted {deleted} pit(s) and all their intervals/intercepts from {project_name!r}.", "success")
        else:
            flash(f"{project_name!r} has no pits to delete.", "error")
        return redirect(url_for("bulk_import_page"))

    @app.route("/projects/new", methods=["POST"])
    def project_new():
        next_page = request.form.get("redirect_to")
        next_page = next_page if next_page in ("pit_new", "projects_page") else "pit_new"
        name = request.form.get("name", "").strip()
        prefix = request.form.get("pit_prefix", "").strip().upper()
        country_raw = request.form.get("country", "").strip()
        company = request.form.get("company", "").strip() or None
        tenement_stage = request.form.get("tenement_stage", "").strip() or None

        if not name:
            flash("A project name is required.", "error")
            return redirect(url_for(next_page))
        country_error = validate_country(country_raw)
        if country_error:
            flash(country_error, "error")
            return redirect(url_for(next_page))
        code_error = validate_project_code(prefix)
        if code_error:
            flash(code_error, "error")
            return redirect(url_for(next_page))
        if tenement_stage and tenement_stage not in TENEMENT_STAGES:
            flash(f"{tenement_stage!r} is not a recognised tenement stage.", "error")
            return redirect(url_for(next_page))

        country = normalize_country(country_raw)
        if company:
            repo.add_company(company)
        try:
            repo.add_project(name, prefix, company=company, country=country, tenement_stage=tenement_stage)
        except RepositoryError as exc:
            flash(str(exc), "error")
            return redirect(url_for(next_page))
        flash(f"Project {name!r} initialised (code {prefix!r}, {country}).", "success")
        return redirect(url_for(next_page))

    @app.route("/projects/<project_name>/stage", methods=["POST"])
    def project_set_stage(project_name: str):
        stage = request.form.get("tenement_stage", "").strip()
        if stage not in TENEMENT_STAGES:
            flash(f"{stage!r} is not a recognised tenement stage.", "error")
        else:
            repo.set_project_tenement_stage(project_name, stage)
            flash(f"{project_name!r} moved to stage: {TENEMENT_STAGE_LABELS[stage]}.", "success")
        return redirect(url_for("projects_page"))

    @app.route("/projects/<project_name>/delete", methods=["POST"])
    def project_delete(project_name: str):
        """Per the user's explicit instruction: deleting a project
        renders ALL of its data obsolete with it -- see
        Repository.delete_project's own cascade."""
        if request.form.get("confirm") != project_name:
            flash("Type the exact project name to confirm deletion.", "error")
            return redirect(url_for("projects_page"))
        repo.delete_project(project_name)
        flash(f"Project {project_name!r} and all of its data have been deleted.", "success")
        return redirect(url_for("projects_page"))

    @app.route("/projects/<project_name>/metal-equivalents", methods=["GET", "POST"])
    def project_metal_equivalents(project_name: str):
        """Feature 1 settings page: a project's own price/recovery ratios
        for converting each logged secondary analyte onto Au's scale.
        No row for an analyte = not configured -- AuEq is never computed
        for it, exactly as `core.metal_equivalent.compute_au_eq_grade`
        itself refuses to guess."""
        if project_name not in [r["name"] for r in repo.list_projects()]:
            flash(f"No such project {project_name!r}.", "error")
            return redirect(url_for("projects_page"))

        if request.method == "POST":
            action = request.form.get("action", "set")
            analyte = request.form.get("analyte", "").strip()
            if action == "delete":
                if analyte:
                    repo.delete_metal_equivalent_config(project_name, analyte)
                    flash(f"Removed metal-equivalent factors for {analyte}.", "success")
            else:
                try:
                    price_ratio = float(request.form.get("price_ratio_to_au", ""))
                    recovery_ratio = float(request.form.get("recovery_ratio_to_au", ""))
                except ValueError:
                    flash("Price ratio and recovery ratio must both be numbers.", "error")
                    return redirect(url_for("project_metal_equivalents", project_name=project_name))
                if not analyte:
                    flash("An analyte name is required.", "error")
                    return redirect(url_for("project_metal_equivalents", project_name=project_name))
                repo.set_metal_equivalent_config(project_name, analyte, price_ratio, recovery_ratio)
                flash(f"{analyte} metal-equivalent factors saved -- AuEq recomputed across the project.", "success")
            return redirect(url_for("project_metal_equivalents", project_name=project_name))

        known_analytes = repo.list_project_analytes(project_name)
        configured = {f.analyte: f for f in repo.get_metal_equivalent_config(project_name)}
        return render_template(
            "project_metal_equivalents.html", project_name=project_name,
            known_analytes=known_analytes, configured=configured,
        )

    @app.route("/projects/<project_name>/ai-settings", methods=["GET", "POST"])
    def project_ai_settings(project_name: str):
        """Feature 4a settings page: a project's own opt-in to the AI
        assistant. Pasting a key here is the only way
        `ai_assistant_enabled` ever becomes True for this project --
        with no key saved (every project's real default), no route in
        this app can reach `core.ai_assistant.call_messages_api`. The
        key itself is write-only from this page's own point of view:
        it is never read back into a rendered template, only whether
        one is configured."""
        if project_name not in [r["name"] for r in repo.list_projects()]:
            flash(f"No such project {project_name!r}.", "error")
            return redirect(url_for("projects_page"))

        if request.method == "POST":
            action = request.form.get("action", "save")
            if action == "clear":
                repo.clear_ai_settings(project_name)
                flash("AI assistant disabled -- API key removed.", "success")
            else:
                api_key = request.form.get("anthropic_api_key", "").strip()
                model = request.form.get("model", "")
                if not api_key:
                    flash("An API key is required to enable the AI assistant.", "error")
                    return redirect(url_for("project_ai_settings", project_name=project_name))
                if model not in AI_MODEL_CHOICES:
                    flash("Choose a model from the list.", "error")
                    return redirect(url_for("project_ai_settings", project_name=project_name))
                repo.save_ai_settings(project_name, api_key, model)
                flash("AI assistant enabled for this project.", "success")
            return redirect(url_for("project_ai_settings", project_name=project_name))

        settings = repo.get_ai_settings(project_name)
        return render_template(
            "project_ai_settings.html", project_name=project_name,
            enabled=ai_assistant_enabled(repo, project_name),
            configured_model=settings["model"] if settings else None,
            model_choices=AI_MODEL_CHOICES,
        )

    @app.route("/projects/<project_name>/assistant")
    def project_assistant(project_name: str):
        """Feature 4b: the chat UI itself. When the project has not
        opted in (no key saved on its own AI settings page), this
        renders a plain explanation and nothing else -- there is no
        code path from here into `run_conversation_turn`/
        `call_messages_api` unless `ai_assistant_enabled` is True, the
        same gate `/projects/<name>/ai-settings` is built around."""
        if project_name not in [r["name"] for r in repo.list_projects()]:
            flash(f"No such project {project_name!r}.", "error")
            return redirect(url_for("projects_page"))

        enabled = ai_assistant_enabled(repo, project_name)
        if not enabled:
            return render_template("ai_assistant.html", project_name=project_name, enabled=False)

        conversations = repo.list_ai_conversations(project_name)
        conversation_id = request.args.get("conversation", type=int)
        if conversation_id not in {c["id"] for c in conversations}:
            conversation_id = conversations[0]["id"] if conversations else None

        messages = []
        pending_plan = None
        if conversation_id is not None:
            for m in repo.list_ai_messages(conversation_id):
                text = extract_text(json.loads(m["content"]))
                if text:  # tool_use/tool_result-only turns have nothing to show as chat text
                    messages.append({"role": m["role"], "text": text})
            pending = repo.list_ai_pending_plans(conversation_id, status="pending")
            if pending:
                plan_block = json.loads(pending[0]["plan_json"])
                pending_plan = {"id": pending[0]["id"], "tool": plan_block["name"], "input": plan_block.get("input", {})}

        search_query = request.args.get("q", "").strip()
        search_results = (
            [{"id": r["id"], "role": r["role"], "text": extract_text(json.loads(r["content"]))} for r in repo.search_ai_messages(project_name, search_query)]
            if search_query else []
        )

        return render_template(
            "ai_assistant.html", project_name=project_name, enabled=True,
            conversations=conversations, conversation_id=conversation_id,
            messages=messages, pending_plan=pending_plan,
            notes=repo.list_ai_notes(project_name),
            search_query=search_query, search_results=search_results,
        )

    @app.route("/projects/<project_name>/assistant/conversations", methods=["POST"])
    def project_assistant_new_conversation(project_name: str):
        title = request.form.get("title", "").strip() or "Conversation"
        conversation_id = repo.create_ai_conversation(project_name, title)
        return redirect(url_for("project_assistant", project_name=project_name, conversation=conversation_id))

    @app.route("/projects/<project_name>/assistant/conversations/<int:conversation_id>/messages", methods=["POST"])
    def project_assistant_send_message(project_name: str, conversation_id: int):
        if not ai_assistant_enabled(repo, project_name):
            flash("AI assistant is not enabled for this project.", "error")
            return redirect(url_for("project_assistant", project_name=project_name))

        user_text = request.form.get("message", "").strip()
        if not user_text:
            flash("Type a message first.", "error")
            return redirect(url_for("project_assistant", project_name=project_name, conversation=conversation_id))

        settings = repo.get_ai_settings(project_name)
        try:
            result = run_conversation_turn(
                repo, project_name, conversation_id, user_text,
                settings["anthropic_api_key"], settings["model"],
            )
        except AnthropicApiError as exc:
            flash(f"The AI assistant could not be reached: {exc}", "error")
        else:
            if result.pending_plan_id is not None:
                flash("The assistant proposed an action -- review it below before it runs.", "success")
        return redirect(url_for("project_assistant", project_name=project_name, conversation=conversation_id))

    def _resolve_pending_plan(plan_id: int):
        plan = repo.get_ai_pending_plan(plan_id)
        if plan is None or plan["status"] != "pending":
            return None, None, None
        conversation = repo.get_ai_conversation(plan["conversation_id"])
        return plan, conversation, json.loads(plan["plan_json"])

    @app.route("/ai/plans/<int:plan_id>/run", methods=["POST"])
    def ai_plan_run(plan_id: int):
        """Runs a queued mutating tool call for real -- the ONLY place
        in this app any of `create_pit`/`save_note`/`regenerate_exports`
        is ever actually invoked, and only once the user has clicked
        this button. `regenerate_exports`'s own `output_dir` is filled
        in here from `app.exports_dir`, never supplied by the model."""
        plan, conversation, block = _resolve_pending_plan(plan_id)
        if plan is None:
            flash("That action is no longer pending.", "error")
            return redirect(url_for("projects_page"))

        spec = TOOL_REGISTRY.get(block["name"])
        args = dict(block.get("input", {}))
        if block["name"] == "regenerate_exports":
            args["output_dir"] = str(app.exports_dir)
        try:
            result = spec.handler(repo, args)
        except (RepositoryError, ValueError, KeyError) as exc:
            flash(f"Could not run the proposed action: {exc}", "error")
        else:
            tool_result = [{"type": "tool_result", "tool_use_id": block["id"], "content": json.dumps(result, default=str)}]
            repo.add_ai_message(plan["conversation_id"], "user", json.dumps(tool_result))
            repo.set_ai_pending_plan_status(plan_id, "executed")
            flash("Action run.", "success")
        return redirect(url_for("project_assistant", project_name=conversation["project"], conversation=plan["conversation_id"]))

    @app.route("/ai/plans/<int:plan_id>/cancel", methods=["POST"])
    def ai_plan_cancel(plan_id: int):
        plan, conversation, block = _resolve_pending_plan(plan_id)
        if plan is None:
            flash("That action is no longer pending.", "error")
            return redirect(url_for("projects_page"))

        tool_result = [{"type": "tool_result", "tool_use_id": block["id"], "content": json.dumps({"cancelled_by_user": True})}]
        repo.add_ai_message(plan["conversation_id"], "user", json.dumps(tool_result))
        repo.set_ai_pending_plan_status(plan_id, "cancelled")
        flash("Action cancelled.", "success")
        return redirect(url_for("project_assistant", project_name=conversation["project"], conversation=plan["conversation_id"]))

    @app.route("/projects/<project_name>/data-health")
    def project_data_health(project_name: str):
        """Feature 7: a consolidated field-QA summary -- no new schema,
        no new write path, purely a read over data `save_interval`'s own
        cascade already keeps internally consistent. See
        core/data_health.py's own module docstring for why this is
        deliberately not a re-check of what that cascade already
        guarantees (interval chaining, Total Depth, negative values)."""
        if project_name not in [r["name"] for r in repo.list_projects()]:
            flash(f"No such project {project_name!r}.", "error")
            return redirect(url_for("projects_page"))

        health = compute_project_data_health(repo, project_name)
        return render_template("project_data_health.html", project_name=project_name, health=health)

    @app.route("/projects")
    def projects_page():
        projects = repo.list_projects()
        by_country: dict[str, list] = {}
        for p in projects:
            by_country.setdefault(p["country"] or "(no country set)", []).append(p)
        return render_template(
            "projects.html",
            companies=repo.list_companies(),
            projects=projects,
            by_country=dict(sorted(by_country.items())),
            tenement_stages=TENEMENT_STAGES,
            tenement_stage_labels=TENEMENT_STAGE_LABELS,
            data_capture_eligible=DATA_CAPTURE_ELIGIBLE_STAGES,
        )

    @app.route("/companies/new", methods=["POST"])
    def company_new():
        name = request.form.get("name", "").strip()
        if name:
            repo.add_company(name)
            flash(f"Company {name!r} added.", "success")
        return redirect(url_for("projects_page"))

    # ------------------------------------------------------------------
    # Tenement portfolio: a company's projects, grouped by country, each
    # colored on a map by its own tenement stage (core/project_setup.py's
    # TENEMENT_STAGE_COLORS) -- the lifecycle-wide view across every
    # title a company has acquired, not just the ones already at the
    # data-capture-eligible stages _pit_form_options filters to.
    # ------------------------------------------------------------------

    @app.route("/portfolio")
    def portfolio_page():
        companies = [r["name"] for r in repo.list_companies()]
        company = request.args.get("company")
        if company not in companies:
            company = companies[0] if companies else None
        projects = repo.list_projects(company=company) if company else []
        by_country: dict[str, list] = {}
        for p in projects:
            by_country.setdefault(p["country"] or "(no country set)", []).append(p)
        return render_template(
            "portfolio.html",
            companies=companies, company=company,
            by_country=dict(sorted(by_country.items())),
            tenement_stage_labels=TENEMENT_STAGE_LABELS,
            tenement_stage_colors=TENEMENT_STAGE_COLORS,
        )

    @app.route("/portfolio/<company>.geojson")
    def portfolio_data(company: str):
        """Every one of the company's projects that has an uploaded
        boundary layer, reprojected to WGS84 and tagged with its own
        tenement-stage color -- Desktop-only (geopandas), degrading to
        an empty FeatureCollection on Android rather than crashing, same
        pattern as every other Module 6 read path."""
        features = []
        for row in repo.list_projects(company=company):
            project = row["name"]
            stage = row["tenement_stage"]
            color = TENEMENT_STAGE_COLORS.get(stage, "#9CA3AF")
            for layer in repo.list_gis_layers(project, purpose="boundary"):
                gdf = _read_layer_as_wgs84(layer)
                if gdf is None:
                    continue
                for geom in gdf.geometry:
                    features.append(
                        {
                            "type": "Feature", "geometry": geom.__geo_interface__,
                            "properties": {
                                "project": project, "tenement_stage": stage,
                                "tenement_stage_label": TENEMENT_STAGE_LABELS.get(stage, "-- not set --"),
                                "color": color,
                            },
                        }
                    )
        return {"type": "FeatureCollection", "features": features}

    # ------------------------------------------------------------------
    # 3D drillhole visualization -- company -> project -> pit(s),
    # draping each interval's own lithology and grade. Cross-platform
    # (Plotly, same as the rest of Module 7).
    # ------------------------------------------------------------------

    @app.route("/drillhole-3d")
    def drillhole_3d_page():
        companies = [r["name"] for r in repo.list_companies()]
        company = request.args.get("company") or None
        if company and company not in companies:
            company = None
        projects = [r["name"] for r in repo.list_projects(company=company)]
        project = request.args.get("project")
        if project not in projects:
            project = projects[0] if projects else None
        pits_in_project = [p.pit_id for p in repo.list_pits() if p.project == project] if project else []
        explicitly_chosen = [p for p in request.args.getlist("pit") if p in pits_in_project]
        # Real bug, reported directly: arriving at this page with no
        # explicit pit choice used to default to EVERY pit in the
        # project at once -- for a real project (137 real pits in
        # Puruni alone), that is hundreds of individual 3D WebGL
        # traces rendered the instant the page loads, heavy enough to
        # freeze the whole browser tab, including its own nav bar, so
        # a geologist landing here had no safe way to click back out
        # again. Capped to a small, genuinely light-to-render default;
        # a geologist who wants more explicitly checks them, at their
        # own informed cost, never forced on page load.
        truncated = False
        if explicitly_chosen:
            selected_pits = explicitly_chosen
        elif pits_in_project:
            selected_pits = pits_in_project[:DRILLHOLE_3D_DEFAULT_PIT_LIMIT]
            truncated = len(pits_in_project) > DRILLHOLE_3D_DEFAULT_PIT_LIMIT
        else:
            selected_pits = []

        color_by = request.args.get("color_by", "lithology")
        if color_by not in DRILLHOLE_3D_COLOR_BY_CHOICES:
            color_by = "lithology"

        fragment = None
        kpis = None
        if selected_pits:
            import plotly.io as pio

            fig = build_drillhole_3d(repo, selected_pits, color_by=color_by)
            try:
                wireframe = build_ore_zone_wireframe(repo, selected_pits)
                if wireframe is not None:
                    add_wireframe_to_figure(fig, wireframe)
            except ImportError as exc:
                # gempy unavailable (Android) or a real Desktop packaging
                # bug -- either way, the drillhole log itself (built
                # above with no gempy dependency) still renders; only the
                # wireframe overlay is skipped. _import_error_message
                # tells the two cases apart (see its own docstring).
                flash(_import_error_message("The gempy 3D ore-zone wireframe", exc), "error")
            fragment = pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="drillhole-3d-chart",
                                   config={"displaylogo": False, "responsive": True,
                                           "toImageButtonOptions": {"format": "png", "scale": 2,
                                                                    "filename": "drillholes_3d"}})
            kpis = drillhole_kpis(repo, selected_pits)

        return render_template(
            "drillhole_3d.html",
            companies=companies, company=company,
            projects=projects, project=project,
            pits_in_project=pits_in_project, selected_pits=selected_pits,
            fragment=fragment, truncated=truncated, pit_limit=DRILLHOLE_3D_DEFAULT_PIT_LIMIT, kpis=kpis,
            color_by=color_by, color_by_choices=DRILLHOLE_3D_COLOR_BY_CHOICES,
        )

    # ------------------------------------------------------------------
    # Geological repository module: a country-level base geology layer
    # (manually uploaded -- see db/schema.sql's own comment on the
    # honest "else, the user must provide this" fallback design), with a
    # selected project's own boundary overlaid on it, and that project's
    # own pit log data pulled onto it automatically if it has any with
    # real coordinates. Desktop-only for the upload/inspect step
    # (geopandas), same as every other Module 6 write path.
    # ------------------------------------------------------------------

    @app.route("/geology-repository")
    def geology_repository_page():
        countries = sorted({r["country"] for r in repo.list_projects() if r["country"]})
        country = request.args.get("country")
        if country not in countries:
            country = countries[0] if countries else None
        country_projects = [r["name"] for r in repo.list_projects(country=country)] if country else []
        selected_project = request.args.get("project")
        if selected_project not in country_projects:
            selected_project = None
        return render_template(
            "geology_repository.html",
            countries=countries, country=country,
            layers=repo.list_country_geology_layers(country) if country else [],
            country_projects=country_projects, selected_project=selected_project,
        )

    @app.route("/geology-repository/upload", methods=["POST"])
    def geology_repository_upload():
        country = request.form.get("country", "")
        upload = request.files.get("file")
        if not upload or not upload.filename:
            flash("No file selected.", "error")
            return redirect(url_for("geology_repository_page", country=country))

        country_dir = app.layers_dir / "_country_geology" / country
        country_dir.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex[:8]
        suffix = Path(upload.filename).suffix.lower()
        try:
            if suffix == ".zip":
                extract_dir = country_dir / f"layer_{token}"
                extract_dir.mkdir()
                zip_path = extract_dir / upload.filename
                upload.save(zip_path)
                with zipfile.ZipFile(zip_path) as zf:
                    zf.extractall(extract_dir)
                zip_path.unlink()
                file_path = _find_extracted_vector_file(extract_dir)
                info = inspect_vector_file(file_path)
                kind, geometry_type = "vector", info.geometry_type
                epsg_code = info.epsg_code
                rel_path = str(file_path.relative_to(app.layers_dir))
            elif suffix in (".tif", ".tiff"):
                file_path = country_dir / f"layer_{token}{suffix}"
                upload.save(file_path)
                info = inspect_raster_file(file_path)
                kind, geometry_type = "raster", None
                epsg_code = info.epsg_code
                rel_path = str(file_path.relative_to(app.layers_dir))
            else:
                flash(
                    f"Unsupported file type {suffix!r} -- upload a zipped shapefile, MapInfo file (.tab/.mif), "
                    "or a GeoTIFF (.tif).",
                    "error",
                )
                return redirect(url_for("geology_repository_page", country=country))
        except GisError as exc:
            flash(f"Could not use that file: {exc}", "error")
            return redirect(url_for("geology_repository_page", country=country))
        except zipfile.BadZipFile:
            flash(f"{upload.filename!r} is not a valid zip file -- zip your vector file's own set of associated files (.shp/.shx/.dbf/.prj, or a MapInfo .tab/.mif bundle) together and try again.", "error")
            return redirect(url_for("geology_repository_page", country=country))
        except ImportError as exc:
            flash(_import_error_message("The geological repository", exc), "error")
            return redirect(url_for("geology_repository_page", country=country))

        repo.add_country_geology_layer(
            CountryGeologyLayer(
                id=None, country=country, kind=kind, file_path=rel_path,
                display_name=Path(upload.filename).stem, epsg_code=epsg_code, geometry_type=geometry_type,
                uploaded_at=dt.datetime.now(),
            )
        )
        flash(f"Uploaded {upload.filename!r} as {country}'s base geology layer.", "success")
        return redirect(url_for("geology_repository_page", country=country))

    @app.route("/geology-repository/<int:layer_id>/delete", methods=["POST"])
    def geology_repository_layer_delete(layer_id: int):
        country = request.form.get("country", "")
        repo.delete_country_geology_layer(layer_id)
        flash("Layer removed.", "success")
        return redirect(url_for("geology_repository_page", country=country))

    @app.route("/geology-repository/<country>.geojson")
    def geology_repository_data(country: str):
        features = []
        for layer in repo.list_country_geology_layers(country):
            gdf = _read_layer_as_wgs84(layer)
            if gdf is None:
                continue
            for geom in gdf.geometry:
                features.append(
                    {"type": "Feature", "geometry": geom.__geo_interface__,
                     "properties": {"layer": layer.display_name, "role": "base_geology"}}
                )

        project = request.args.get("project")
        if project and project in [r["name"] for r in repo.list_projects(country=country)]:
            # the project's own boundary, overlaid on the country's base layer
            for layer in repo.list_gis_layers(project, purpose="boundary"):
                gdf = _read_layer_as_wgs84(layer)
                if gdf is None:
                    continue
                for geom in gdf.geometry:
                    features.append(
                        {"type": "Feature", "geometry": geom.__geo_interface__,
                         "properties": {"layer": layer.display_name, "role": "project_boundary", "project": project}}
                    )
            # the agent's own loop: pull this project's pit log data, if
            # it has real logged coordinates, straight onto the same map --
            # the same CRS auto-detection the live map and GIS pages use.
            epsg_code = repo.get_project_epsg_code(project) or _suggested_epsg(project)
            if epsg_code is not None:
                try:
                    zone, northern = epsg_to_utm_zone(epsg_code)
                    for pit in repo.list_pits():
                        if pit.project != project:
                            continue
                        lon, lat = utm_to_wgs84(pit.easting, pit.northing, zone, northern)
                        features.append(
                            {
                                "type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                                "properties": {"pit_id": pit.pit_id, "project": project, "role": "pit"},
                            }
                        )
                except GisError:
                    pass
        return {"type": "FeatureCollection", "features": features}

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

    @app.route("/pits/compare")
    def pit_compare():
        """Feature 10: side-by-side pit comparison -- pick two or more
        pits and see their own interval logs/grades together on a
        shared depth scale, the way GeoChem Explorer's own "Hole
        Comparison" modal is described in its user guide. Fewer than
        two pits picked (the default, nothing selected yet) is an
        honest "pick some pits" state, not an error."""
        project = _current_project()
        all_pit_ids = sorted(p.pit_id for p in repo.list_pits() if p.project == project) if project else []
        selected = [pid for pid in request.args.getlist("pit") if pid in all_pit_ids]

        columns = build_pit_comparison(repo, selected) if len(selected) >= 2 else []
        fragment = None
        if columns:
            import plotly.io as pio

            fig = build_pit_comparison_figure(columns)
            fragment = pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="pit-compare-chart")

        return render_template(
            "pit_compare.html",
            projects=[r["name"] for r in repo.list_projects()], project=project,
            all_pit_ids=all_pit_ids, selected=selected, columns=columns, fragment=fragment,
        )

    @app.route("/pits/<pit_id>/edit", methods=["GET", "POST"])
    def pit_edit(pit_id: str):
        pit = repo.get_pit(pit_id)
        if pit is None:
            flash(f"No such pit {pit_id!r}.", "error")
            return redirect(url_for("dashboard"))
        options = _pit_form_options()
        if request.method == "POST":
            try:
                updates = {
                    "easting": float(request.form["easting"]),
                    "northing": float(request.form["northing"]),
                    "rl": float(request.form["rl"]),
                    "logger": request.form["logger"],
                    "date": dt.date.fromisoformat(request.form["date"]),
                    "landform": request.form["landform"],
                    "comments": request.form["comments"],
                    "pit_condition": request.form.get("pit_condition") or None,
                    "pit_type": request.form.get("pit_type") or None,
                    "max_depth_m": float(request.form["max_depth_m"]),
                }
            except (ValueError, KeyError) as exc:
                flash(f"Could not save: {exc}", "error")
                return render_template("pit_edit.html", pit=pit, form=request.form, **options)
            errors = repo.update_pit_header(pit_id, updates)
            if errors:
                flash("; ".join(e.message for e in errors), "error")
                return render_template("pit_edit.html", pit=pit, form=request.form, **options)
            flash(f"Pit {pit_id} collar data updated.", "success")
            return redirect(url_for("pit_detail", pit_id=pit_id))
        form = {
            "easting": pit.easting, "northing": pit.northing, "rl": pit.rl, "logger": pit.logger,
            "date": pit.date.isoformat(), "landform": pit.landform, "comments": pit.comments,
            "pit_condition": pit.pit_condition or "", "pit_type": pit.pit_type or "",
            "max_depth_m": pit.max_depth_m,
        }
        return render_template("pit_edit.html", pit=pit, form=form, **options)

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
        analytes = repo.list_project_analytes(pit.project)
        secondary_by_seq = repo.get_interval_secondary_grades(pit_id)
        return render_template(
            "assay_entry.html", pit=pit, intervals=intervals, analytes=analytes,
            secondary_by_seq=secondary_by_seq,
        )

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
            return redirect(url_for("assay_entry", pit_id=pit_id))

        # Feature 1 -- secondary analytes (Ag, a base metal, ...), one
        # optional field per analyte already known to this project plus
        # an optional "new analyte" pair to introduce one for the first
        # time. A field left blank clears that one analyte's own weight
        # for this interval (same convention as Au Weight itself) --
        # never a fabricated number standing in for "not logged".
        pit = repo.get_pit(pit_id)
        known_analytes = repo.list_project_analytes(pit.project) if pit else []

        grades: dict[str, float] = {}
        bad_values: list[str] = []
        for analyte in known_analytes:
            raw_secondary = request.form.get(f"secondary__{analyte}", "").strip()
            if raw_secondary == "":
                continue
            try:
                grades[analyte] = float(raw_secondary)
            except ValueError:
                bad_values.append(analyte)
        new_name = request.form.get("new_analyte_name", "").strip()
        new_weight = request.form.get("new_analyte_weight_g", "").strip()
        if new_name and new_weight:
            try:
                grades[new_name] = float(new_weight)
            except ValueError:
                bad_values.append(new_name)
        for analyte in bad_values:
            flash(f"{analyte} weight is not a number -- not saved.", "error")

        if grades or known_analytes:
            secondary_errors = repo.save_interval_secondary_grades(pit_id, seq, grades)
            for e in secondary_errors:
                flash(e.message, "error")

        flash(f"Interval {seq} assay saved.", "success")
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
    # Module 4B -- geospatially-constrained MRE/kriging targets.
    # Desktop-only (reuses Module 6's geopandas/shapely boundary-polygon
    # reading, see core/mre_geospatial.py). A target reuses an existing
    # uploaded `gis_layers` row (purpose='block') as its boundary
    # polygon rather than a second, parallel upload mechanism.
    # ------------------------------------------------------------------

    @app.route("/mre-targets")
    def mre_targets_list():
        project = _current_project()
        targets = repo.list_mre_targets(project) if project else []
        return render_template(
            "mre_targets_list.html",
            projects=[r["name"] for r in repo.list_projects()], project=project, targets=targets,
        )

    def _mre_param_ranges() -> dict:
        """Shared range/choice context for the target-creation form and
        the "Edit parameters" form on the detail page -- one place to
        keep these in sync with core/mre_geospatial.py's own validators."""
        return dict(
            dilution_range=DILUTION_PCT_RANGE, sg_range=SPECIFIC_GRAVITY_RANGE,
            variogram_choices=VARIOGRAM_MODEL_CHOICES, block_size_range=BLOCK_SIZE_M_RANGE,
            max_radius_range=MAX_SEARCH_RADIUS_M_RANGE, ga_pop_range=GA_POPULATION_SIZE_RANGE,
            ga_gen_range=GA_GENERATIONS_RANGE,
        )

    @app.route("/mre-targets/new", methods=["GET", "POST"])
    def mre_target_new():
        project = _current_project()
        boundary_layers = repo.list_gis_layers(project, purpose="block") if project else []
        if request.method == "POST":
            project = request.form.get("project", "")
            target_id = request.form.get("target_id", "").strip()
            try:
                boundary_layer_id = int(request.form["boundary_layer_id"])
                dilution_pct = float(request.form["dilution_pct"])
                specific_gravity = float(request.form["specific_gravity"])
                variogram_model_choice = request.form.get("variogram_model_choice", "spherical")
                block_size_m = float(request.form.get("block_size_m") or 20.0)
                max_search_radius_m = float(request.form.get("max_search_radius_m") or 25.0)
                ga_population_size = int(request.form.get("ga_population_size") or 40)
                ga_generations = int(request.form.get("ga_generations") or 60)
                validate_dilution_pct(dilution_pct)
                validate_specific_gravity(specific_gravity)
                validate_variogram_model_choice(variogram_model_choice)
                validate_block_size_m(block_size_m)
                validate_max_search_radius_m(max_search_radius_m)
                validate_ga_config(ga_population_size, ga_generations)
                repo.create_mre_target(MreTarget(
                    target_id=target_id, project=project, boundary_layer_id=boundary_layer_id,
                    dilution_pct=dilution_pct, specific_gravity=specific_gravity, created_at=dt.datetime.now(),
                    variogram_model_choice=variogram_model_choice, block_size_m=block_size_m,
                    max_search_radius_m=max_search_radius_m, ga_population_size=ga_population_size,
                    ga_generations=ga_generations,
                ))
            except (KeyError, ValueError) as exc:
                flash(f"Could not create target: {exc}", "error")
                return render_template(
                    "mre_target_new.html", projects=[r["name"] for r in repo.list_projects()], project=project,
                    boundary_layers=boundary_layers, form=request.form, **_mre_param_ranges(),
                )
            except Exception as exc:  # sqlite IntegrityError (duplicate/missing FK), etc.
                flash(f"Could not create target: {exc}", "error")
                return redirect(url_for("mre_target_new", project=project))
            flash(f"Target {target_id} created. Edit its parameters below if needed, then run its estimation.", "success")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        return render_template(
            "mre_target_new.html", projects=[r["name"] for r in repo.list_projects()], project=project,
            boundary_layers=boundary_layers, form={}, **_mre_param_ranges(),
        )

    @app.route("/mre-targets/<target_id>/params", methods=["POST"])
    def mre_target_params(target_id: str):
        """Edits a target's own estimation input settings any time
        before (or between) runs -- the user's own explicit "editable
        ... prior to the block modelling building process" request.
        Invalidates any existing block model (see
        `Repository.update_mre_target_params`'s own docstring) rather
        than leaving a stored result that no longer matches its own
        recorded settings."""
        target = repo.get_mre_target(target_id)
        if target is None:
            flash(f"No such target {target_id!r}.", "error")
            return redirect(url_for("mre_targets_list"))
        try:
            updates = {
                "dilution_pct": float(request.form["dilution_pct"]),
                "specific_gravity": float(request.form["specific_gravity"]),
                "variogram_model_choice": request.form.get("variogram_model_choice", "spherical"),
                "block_size_m": float(request.form["block_size_m"]),
                "max_search_radius_m": float(request.form["max_search_radius_m"]),
                "ga_population_size": int(request.form["ga_population_size"]),
                "ga_generations": int(request.form["ga_generations"]),
            }
        except (KeyError, ValueError) as exc:
            flash(f"Could not update parameters: {exc}", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        errors = repo.update_mre_target_params(target_id, updates)
        if errors:
            for err in errors:
                flash(f"Could not update parameters: {err.message}", "error")
        else:
            msg = "Parameters updated."
            if target.estimated_at is not None:
                msg += " The previous block model was cleared -- run estimation again to get a new result."
            flash(msg, "success")
        return redirect(url_for("mre_target_detail", target_id=target_id))

    @app.route("/mre-targets/<target_id>")
    def mre_target_detail(target_id: str):
        target = repo.get_mre_target(target_id)
        if target is None:
            flash(f"No such target {target_id!r}.", "error")
            return redirect(url_for("mre_targets_list"))
        boundary_layer = repo.get_gis_layer(target.boundary_layer_id)
        blocks = repo.get_mre_target_blocks(target_id)
        totals = None
        if blocks:
            totals = {
                "n_blocks": len(blocks),
                "tonnage_t": sum(b.tonnage_t for b in blocks),
                "resource_oz": sum(b.resource_oz for b in blocks),
                "by_class": {
                    cls: sum(1 for b in blocks if b.classification == cls)
                    for cls in ("Measured", "Indicated", "Inferred")
                },
            }
        # Feature 1: which secondary-analyte columns to show, if any --
        # a block's own dict may be empty even when the project has
        # analytes configured (e.g. this particular run predates them).
        secondary_analytes: list[str] = []
        for b in blocks:
            for analyte in b.secondary_grades_g_m3:
                if analyte not in secondary_analytes:
                    secondary_analytes.append(analyte)
        secondary_analytes.sort()
        stored = repo.get_mre_target_settings(target_id)
        try:
            from core.block_model import EstimationSettings

            est = EstimationSettings.from_dict(stored.get("estimation")).to_dict()
        except ImportError:
            est = {}
        if totals is not None:
            totals["volume_m3"] = sum(b.volume_m3 for b in blocks)
            totals["n_columns"] = len({(round(b.block_x, 3), round(b.block_y, 3)) for b in blocks})
            totals["block_height_m"] = blocks[0].thickness_m
            totals["by_class_oz"] = {
                cls: sum(b.resource_oz for b in blocks if b.classification == cls)
                for cls in ("Measured", "Indicated", "Inferred")
            }
        # A big model's table is capped on the page; the CSV/shapefile export carries every block.
        table_limit = 1000
        return render_template(
            "mre_target_detail.html", target=target, boundary_layer=boundary_layer, blocks=blocks[:table_limit],
            totals=totals, secondary_analytes=secondary_analytes, est=est, run=stored.get("run") or {},
            saved_variogram=stored.get("variogram") or {}, table_limit=table_limit,
        )

    @app.route("/mre-targets/<target_id>/estimate", methods=["POST"])
    def mre_target_estimate(target_id: str):
        target = repo.get_mre_target(target_id)
        if target is None:
            flash(f"No such target {target_id!r}.", "error")
            return redirect(url_for("mre_targets_list"))
        boundary_layer = repo.get_gis_layer(target.boundary_layer_id)
        try:
            secondary_analytes = repo.list_project_analytes(target.project)
            factors = repo.get_metal_equivalent_config(target.project)
            result = estimate_target(
                repo, target, boundary_layer, app.layers_dir,
                secondary_analytes=secondary_analytes, factors=factors,
            )
            repo.save_target_estimation(target_id, result.variogram, result.blocks)
            if result.run_info is not None:
                repo.update_mre_target_settings(target_id, run=result.run_info)
            flash(
                f"Estimated {len(result.blocks)} blocks from {result.n_samples} samples across "
                f"{result.n_pits} pits ({_run_summary(result.run_info)}). Classification is INDICATIVE pending "
                "Competent Person review.",
                "success",
            )
        except GisError as exc:
            flash(f"Could not estimate target: {exc}", "error")
        except ImportError as exc:
            flash(_import_error_message("Geospatial MRE", exc), "error")
        return redirect(url_for("mre_target_detail", target_id=target_id))

    def _mre_target_or_none(target_id: str):
        target = repo.get_mre_target(target_id)
        if target is None or target.estimated_at is None:
            return None, None, None
        boundary_layer = repo.get_gis_layer(target.boundary_layer_id)
        blocks = repo.get_mre_target_blocks(target_id)
        return target, boundary_layer, blocks

    @app.route("/mre-targets/<target_id>/map.jpg")
    def mre_target_map(target_id: str):
        target, boundary_layer, blocks = _mre_target_or_none(target_id)
        if target is None:
            flash(f"Target {target_id!r} has not been estimated yet.", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        maps_dir = app.layers_dir / target.project / "mre_maps"
        maps_dir.mkdir(parents=True, exist_ok=True)
        out_path = maps_dir / f"{target_id}.jpg"
        try:
            generate_target_resource_map(repo, target, boundary_layer, app.layers_dir, out_path)
        except GisError as exc:
            flash(f"Could not generate the map: {exc}", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        return send_from_directory(maps_dir, out_path.name)

    @app.route("/mre-targets/<target_id>/report.<fmt>")
    def mre_target_report(target_id: str, fmt: str):
        target, boundary_layer, blocks = _mre_target_or_none(target_id)
        if target is None:
            flash(f"Target {target_id!r} has not been estimated yet.", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        if fmt not in ("xlsx", "docx", "pdf"):
            flash(f"Unsupported report format {fmt!r}.", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))

        reports_dir = app.layers_dir / target.project / "mre_reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        run_info = repo.get_mre_target_settings(target_id).get("run")
        try:
            if fmt == "xlsx":
                out_path = generate_target_xlsx(target, blocks, reports_dir / f"{target_id}.xlsx", run_info=run_info)
            else:
                # Always regenerated fresh, never reused from a previous
                # run -- this used to skip regeneration whenever a file
                # already sat at this path, so a target re-estimated
                # after its first report (different blocks, boundary or
                # classification) kept embedding the FIRST run's own
                # stale map image in every later PDF/DOCX report, out of
                # step with that same report's own current block table.
                # The standalone JPEG route (mre_target_map, above)
                # never had this bug -- it always regenerates -- so this
                # now matches it exactly, the same "live view, never a
                # stale cache" rule every other Module 4B output holds
                # itself to.
                map_path = app.layers_dir / target.project / "mre_maps" / f"{target_id}.jpg"
                map_path.parent.mkdir(parents=True, exist_ok=True)
                generate_target_resource_map(repo, target, boundary_layer, app.layers_dir, map_path)
                from webapp.mre_extra import report_figures

                try:
                    figures = report_figures(repo, target, boundary_layer, app.layers_dir)
                except (GisError, ValueError, RuntimeError) as exc:
                    # The figures enrich the report; a figure failure must not cost the user the report itself.
                    app.logger.warning("Report figures for %s failed: %s", target_id, exc)
                    figures = {}
                if fmt == "docx":
                    out_path = generate_target_docx(target, blocks, map_path, reports_dir / f"{target_id}.docx",
                                                    run_info=run_info, figures=figures)
                else:
                    out_path = generate_target_pdf(target, blocks, map_path, reports_dir / f"{target_id}.pdf",
                                                   run_info=run_info, figures=figures)
        except (GisError, ImportError) as exc:
            flash(f"Could not generate the {fmt.upper()} report: {exc}", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        return send_from_directory(reports_dir, out_path.name, as_attachment=True)

    @app.route("/mre-targets/<target_id>/blocks.zip")
    def mre_target_blocks_shapefile(target_id: str):
        """The 2D surface output: every estimated block as a real
        20x20m (or whatever block size was used) square polygon
        feature, downloadable as a real ESRI shapefile (.shp/.shx/.dbf/
        .prj, zipped) -- the user's own explicit "transformed into
        downloadable ESRI shapefile with all its associated working
        files" request."""
        target, _, _ = _mre_target_or_none(target_id)
        if target is None:
            flash(f"Target {target_id!r} has not been estimated yet.", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        reports_dir = app.layers_dir / target.project / "mre_reports"
        try:
            zip_path = export_target_blocks_shapefile(repo, target, app.layers_dir, reports_dir)
        except (GisError, ImportError) as exc:
            flash(f"Could not export the block shapefile: {exc}", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        return send_from_directory(reports_dir, zip_path.name, as_attachment=True)

    # ------------------------------------------------------------------
    # Feature 2 -- pit-shell nested-floor export. A shell's own
    # geometry/floor/tonnage is a LIVE view (core.mre_geospatial.
    # build_target_shells) over this target's current block model --
    # never stored, so configuring/removing one needs no recompute
    # cascade of its own.
    # ------------------------------------------------------------------

    @app.route("/mre-targets/<target_id>/shells", methods=["GET", "POST"])
    def mre_target_shells(target_id: str):
        target = repo.get_mre_target(target_id)
        if target is None:
            flash(f"No such target {target_id!r}.", "error")
            return redirect(url_for("mre_targets_list"))

        if request.method == "POST":
            label = request.form.get("label", "").strip()
            colour_hex = request.form.get("colour_hex", "").strip()
            try:
                cutoff_g_m3 = float(request.form.get("cutoff_g_m3", ""))
            except ValueError:
                flash("Cutoff grade must be a number.", "error")
                return redirect(url_for("mre_target_shells", target_id=target_id))
            if not label or not colour_hex:
                flash("A label and a colour are required.", "error")
                return redirect(url_for("mre_target_shells", target_id=target_id))
            try:
                repo.add_mre_target_shell(target_id, cutoff_g_m3, colour_hex, label)
            except Exception as exc:  # sqlite IntegrityError on a duplicate cutoff
                flash(f"Could not add shell: {exc}", "error")
            else:
                flash(f"Shell {label!r} ({cutoff_g_m3:g} g/m³) added.", "success")
            return redirect(url_for("mre_target_shells", target_id=target_id))

        shells_config = repo.list_mre_target_shells(target_id)
        shells = []
        if target.estimated_at is not None and shells_config:
            try:
                shells = build_target_shells(repo, target, shells_config)
            except ImportError as exc:
                flash(_import_error_message("Pit shells", exc), "error")
        return render_template(
            "mre_target_shells.html", target=target, shells_config=shells_config, shells=shells,
        )

    @app.route("/mre-targets/<target_id>/shells/<int:shell_id>/delete", methods=["POST"])
    def mre_target_shell_delete(target_id: str, shell_id: int):
        repo.delete_mre_target_shell(shell_id)
        flash("Shell removed.", "success")
        return redirect(url_for("mre_target_shells", target_id=target_id))

    @app.route("/mre-targets/<target_id>/shells.zip")
    def mre_target_shells_shapefile(target_id: str):
        target = repo.get_mre_target(target_id)
        if target is None:
            flash(f"No such target {target_id!r}.", "error")
            return redirect(url_for("mre_targets_list"))
        shells_config = repo.list_mre_target_shells(target_id)
        reports_dir = app.layers_dir / target.project / "mre_reports"
        try:
            shells = build_target_shells(repo, target, shells_config)
            zip_path = export_target_shells_shapefile(repo, target, shells, app.layers_dir, reports_dir)
        except (GisError, ImportError) as exc:
            flash(f"Could not export the shell shapefile: {exc}", "error")
            return redirect(url_for("mre_target_shells", target_id=target_id))
        return send_from_directory(reports_dir, zip_path.name, as_attachment=True)

    @app.route("/mre-targets/<target_id>/block-model-3d")
    def mre_target_block_model_3d(target_id: str):
        """The real 3D block-model "buildup" view -- every one of this
        target's own kriged blocks drawn as a real 3D cuboid at its own
        real elevation (`core.geomodel_3d.build_block_model_figure`),
        with the target's own real gempy ore-zone wireframe overlaid
        where one is fittable. This is the actual gap the user reported
        ("the 3d block modelling is not been implemented at all based
        on the gempy workings"): until now a geologist could only see a
        flat 2D block map or a 3D wireframe with no blocks in it; this
        page is the first place both appear together."""
        target, boundary_layer, blocks = _mre_target_or_none(target_id)
        if target is None:
            flash(f"Target {target_id!r} has not been estimated yet.", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))

        from core import mre_plots

        color_choices = dict(mre_plots.COLOR_BY)
        color_choices["shell"] = "Pit shell"
        color_by = request.args.get("color_by", "grade")
        if color_by not in color_choices:
            color_by = "grade"
        try:
            cutoff = max(0.0, float(request.args.get("cutoff") or 0.0))
        except ValueError:
            cutoff = 0.0
        try:
            ve = float(request.args.get("ve")) if request.args.get("ve") else None
            ve = min(max(ve, 1.0), 100.0) if ve is not None else None
        except ValueError:
            ve = None
        def _flag(name: str, default: bool) -> bool:
            # The form sends a hidden "0" then the checkbox's "1": the last value wins.
            values = request.args.getlist(name)
            return values[-1] == "1" if values else default

        show_holes = _flag("holes", True)
        show_surface = _flag("surface", True)
        show_wireframe = _flag("wireframe", False)

        # Same "never trap the user" care drillhole_3d_page's own pit-count cap already takes -- see
        # BLOCK_MODEL_3D_DEFAULT_BLOCK_LIMIT's own comment. All blocks of a column stay together: the cap
        # keeps whole columns, so the view never shows half-built columns.
        truncated = len(blocks) > BLOCK_MODEL_3D_DEFAULT_BLOCK_LIMIT
        rendered_blocks = blocks[:BLOCK_MODEL_3D_DEFAULT_BLOCK_LIMIT] if truncated else blocks

        wireframe = None
        pits = []
        try:
            pits = pits_in_boundary(repo, target.project, boundary_layer, app.layers_dir)
        except (GisError, ImportError):
            pits = []
        if show_wireframe or color_by == "shell":
            try:
                wireframe = build_ore_zone_wireframe(repo, [p.pit_id for p in pits])
            except ImportError as exc:
                # gempy unavailable, or a real Desktop packaging bug -- the blocks still render; only the
                # wireframe overlay is skipped.
                flash(_import_error_message("The gempy 3D ore-zone wireframe overlay", exc), "error")

        import plotly.io as pio

        if color_by == "shell":
            shells_config = repo.list_mre_target_shells(target_id)
            fig = build_block_model_figure(rendered_blocks, wireframe=wireframe, color_by="shell",
                                           shells=shells_config)
        else:
            surface = None
            if show_surface and len(pits) >= 3:
                xs = [b.block_x for b in rendered_blocks]
                ys = [b.block_y for b in rendered_blocks]
                pad = target.block_size_m
                surface = mre_plots.surface_grid(pits, (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad))
            drillholes = mre_plots.drillholes_for_pits(repo, pits) if show_holes else None
            fig = mre_plots.block_model_3d(
                rendered_blocks, color_by=color_by, cutoff=cutoff, exaggeration=ve, drillholes=drillholes,
                wireframe=wireframe if show_wireframe else None, surface=surface,
                title=f"{target.target_id}: {len(rendered_blocks)} regular blocks "
                      f"({target.block_size_m:g} x {target.block_size_m:g} x "
                      f"{rendered_blocks[0].thickness_m:g} m), coloured by {color_choices[color_by].lower()}"
                      if rendered_blocks else target.target_id)
        fragment = pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="block-model-3d-chart")

        return render_template(
            "mre_target_block_model_3d.html",
            target=target, fragment=fragment, color_by=color_by,
            color_by_choices=list(color_choices), color_labels=color_choices,
            n_blocks=len(blocks), truncated=truncated, block_limit=BLOCK_MODEL_3D_DEFAULT_BLOCK_LIMIT,
            has_wireframe=wireframe is not None, cutoff=cutoff, ve=ve, show_holes=show_holes,
            show_surface=show_surface, show_wireframe=show_wireframe,
            auto_ve=mre_plots.auto_exaggeration(blocks) if blocks else 1.0,
        )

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
    # Module 6 -- GIS mapping. Desktop-only: geopandas/rasterio/fiona/
    # pyproj have no confirmed Chaquopy/Android build path (docs/
    # GIS_MAPPING.md). Uploaded files are kept exactly as uploaded,
    # under app.layers_dir/<project>/ (schema.sql's own comment).
    # ------------------------------------------------------------------

    def _current_project() -> str | None:
        name = request.args.get("project") or request.form.get("project")
        projects = [r["name"] for r in repo.list_projects()]
        if name in projects:
            return name
        return projects[0] if projects else None

    def _project_blocks(project: str) -> list[Block]:
        """Blocks offered in the Analytics shape filter's own dropdown --
        `Block` has no project field of its own (Module 4's own design,
        see core/models.py), so "belongs to this project" is read off
        whether any of its member pits do."""
        project_pit_ids = {p.pit_id for p in repo.list_pits() if p.project == project}
        return [b for b in repo.list_blocks() if project_pit_ids & set(b.pit_ids)]

    def _project_polygon_layers(project: str) -> list[GisLayer]:
        """The uploaded vector layers that could plausibly serve as a
        shape to filter pits by -- point-in-polygon only makes sense
        against a Polygon/MultiPolygon layer, so a line/point layer is
        never offered here even though it's still listed on the GIS
        Maps page for other purposes."""
        return [
            layer for layer in repo.list_gis_layers(project)
            if layer.geometry_type in ("Polygon", "MultiPolygon")
        ]

    def _project_shells(project: str) -> list[dict]:
        """Feature 6: every configured pit shell across this project's
        own Module 4B targets, offered in the Analytics shape filter's
        dropdown alongside Blocks and GIS boundary layers. Returns
        plain dicts (not `MreTargetShell`s) since the template also
        needs each shell's own `target_id` for a readable label, which
        the dataclass itself does carry but a flatter shape is simpler
        to render."""
        shells = []
        for target in repo.list_mre_targets(project):
            for shell in repo.list_mre_target_shells(target.target_id):
                shells.append({"id": shell.id, "target_id": target.target_id, "label": shell.label, "cutoff_g_m3": shell.cutoff_g_m3})
        return shells

    def _suggested_epsg(project: str) -> int | None:
        """Module 6's CRS-detection agent: KNOWN_PROJECT_EPSG by name
        first (the two real, hand-confirmed projects), else
        core.gis.detect_epsg_for_project using the project's own country
        (set at initialisation -- core/project_setup.py) and one of its
        own already-logged pits' raw coordinates. Returns None rather
        than raising if nothing can be detected -- this is always a
        suggestion for the geologist to confirm, never applied on its
        own (schema.sql's own comment on epsg_code)."""
        if project in KNOWN_PROJECT_EPSG:
            return KNOWN_PROJECT_EPSG[project]
        pits = [p for p in repo.list_pits() if p.project == project]
        if not pits:
            return None
        project_row = next((r for r in repo.list_projects() if r["name"] == project), None)
        country = project_row["country"] if project_row else None
        try:
            return detect_epsg_for_project(country, pits[0].easting, pits[0].northing, project_name=project)
        except GisError:
            return None

    def _read_layer_as_wgs84(layer):
        """Reads one catalogued vector layer and reprojects it to
        WGS84, for the live map / portfolio / geological repository
        .geojson endpoints. Returns None on ANY failure -- not just
        ImportError (Android, no geopandas) -- so one unreadable layer
        (a file moved/deleted by hand, a transient Windows file-sharing
        lock on a just-extracted shapefile, a corrupt upload that
        slipped past upload-time validation) skips gracefully instead
        of raising uncaught out of a JSON endpoint. That gap was a real,
        reproduced bug: the uncaught exception 500'd the whole
        .geojson response, and every one of these pages' own client-
        side JS swallows a failed fetch silently -- from the geologist's
        side, an uploaded layer that fails to read this way looked
        exactly like "nothing is visualized," with no error anywhere."""
        try:
            import geopandas as gpd

            return gpd.read_file(app.layers_dir / layer.file_path).to_crs(epsg=4326)
        except Exception:
            # ImportError (Android, no geopandas) and every other read
            # failure are handled identically here: every call site just
            # skips this one layer either way.
            return None

    @app.route("/gis")
    def gis_page():
        project = _current_project()
        layers = repo.list_gis_layers(project) if project else []
        maps_dir = app.layers_dir / (project or "") / "maps"
        maps = sorted(maps_dir.glob("*.png")) if maps_dir.exists() else []
        return render_template(
            "gis.html",
            projects=[r["name"] for r in repo.list_projects()],
            project=project,
            epsg_code=repo.get_project_epsg_code(project) if project else None,
            suggested_epsg=_suggested_epsg(project) if project else None,
            layers=layers,
            blocks=repo.list_blocks() if project else [],
            maps=[m.name for m in maps],
        )

    @app.route("/gis/epsg", methods=["POST"])
    def gis_set_epsg():
        project = request.form.get("project", "")
        raw = request.form.get("epsg_code", "").strip()
        try:
            repo.set_project_epsg_code(project, int(raw))
            flash(f"{project}: CRS set to EPSG:{raw}.", "success")
        except (ValueError, TypeError):
            flash(f"{raw!r} is not a valid EPSG code (an integer, e.g. 32621).", "error")
        return redirect(url_for("gis_page", project=project))

    @app.route("/gis/upload", methods=["POST"])
    def gis_upload():
        project = request.form.get("project", "")
        purpose = request.form.get("purpose", "other")
        upload = request.files.get("file")
        if not upload or not upload.filename:
            flash("No file selected.", "error")
            return redirect(url_for("gis_page", project=project))

        project_dir = app.layers_dir / project
        project_dir.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex[:8]
        suffix = Path(upload.filename).suffix.lower()

        try:
            if suffix == ".zip":
                # A vector layer: a zipped shapefile (.shp + .shx + .dbf +
                # .prj + optionally .cpg) -- the "associated files which
                # make it valid" a shapefile actually needs, not just the
                # .shp alone.
                extract_dir = project_dir / f"layer_{token}"
                extract_dir.mkdir()
                zip_path = extract_dir / upload.filename
                upload.save(zip_path)
                with zipfile.ZipFile(zip_path) as zf:
                    zf.extractall(extract_dir)
                zip_path.unlink()
                file_path = _find_extracted_vector_file(extract_dir)
                info = inspect_vector_file(file_path)
                kind, geometry_type = "vector", info.geometry_type
                epsg_code = info.epsg_code
                rel_path = str(file_path.relative_to(app.layers_dir))
            elif suffix in (".tif", ".tiff"):
                file_path = project_dir / f"layer_{token}{suffix}"
                upload.save(file_path)
                info = inspect_raster_file(file_path)
                kind, geometry_type = "raster", None
                epsg_code = info.epsg_code
                rel_path = str(file_path.relative_to(app.layers_dir))
            else:
                flash(
                    f"Unsupported file type {suffix!r} -- upload a zipped shapefile, MapInfo file (.tab/.mif), "
                    "or a GeoTIFF (.tif).",
                    "error",
                )
                return redirect(url_for("gis_page", project=project))
        except GisError as exc:
            flash(f"Could not use that file: {exc}", "error")
            return redirect(url_for("gis_page", project=project))
        except zipfile.BadZipFile:
            # Confirmed as a real gap, not hypothetical, by actually
            # clicking the real Upload button against a malformed file
            # in a real browser and watching it crash uncaught into a
            # raw 500 instead of this clean message.
            flash(f"{upload.filename!r} is not a valid zip file -- zip your vector file's own set of associated files (.shp/.shx/.dbf/.prj, or a MapInfo .tab/.mif bundle) together and try again.", "error")
            return redirect(url_for("gis_page", project=project))
        except ImportError as exc:
            # geopandas/rasterio etc. are Desktop-only (requirements-android.txt
            # deliberately excludes them -- see docs/GIS_MAPPING.md); on Android
            # this route must say so, not crash with a bare ModuleNotFoundError.
            # On Desktop, the same exception means a real packaging bug --
            # _import_error_message tells the two apart (see its own docstring).
            flash(_import_error_message("GIS Maps", exc), "error")
            return redirect(url_for("gis_page", project=project))

        repo.add_gis_layer(
            GisLayer(
                id=None, project=project, purpose=purpose, kind=kind, file_path=rel_path,
                display_name=Path(upload.filename).stem, epsg_code=epsg_code, geometry_type=geometry_type,
                uploaded_at=dt.datetime.now(),
            )
        )
        flash(f"Uploaded {upload.filename!r} (EPSG:{epsg_code}, {kind}).", "success")
        return redirect(url_for("gis_page", project=project))

    @app.route("/gis/layers/<int:layer_id>/delete", methods=["POST"])
    def gis_layer_delete(layer_id: int):
        layer = repo.get_gis_layer(layer_id)
        if layer:
            repo.delete_gis_layer(layer_id)
            flash(f"Removed layer {layer.display_name!r}.", "success")
        return redirect(url_for("gis_page", project=request.form.get("project", "")))

    @app.route("/gis/generate/pit-grade-map", methods=["POST"])
    def gis_generate_pit_grade_map():
        project = request.form.get("project", "")
        maps_dir = app.layers_dir / project / "maps"
        maps_dir.mkdir(parents=True, exist_ok=True)
        out_path = maps_dir / f"pit_grade_map_{dt.datetime.now():%Y%m%d_%H%M%S}.png"
        try:
            generate_pit_grade_map(repo, project, app.layers_dir, out_path)
            flash(f"Generated {out_path.name}.", "success")
        except GisError as exc:
            flash(f"Could not generate the map: {exc}", "error")
        except ImportError as exc:
            flash(_import_error_message("GIS Maps", exc), "error")
        return redirect(url_for("gis_page", project=project))

    @app.route("/gis/generate/resource-map", methods=["POST"])
    def gis_generate_resource_map():
        project = request.form.get("project", "")
        block_id = request.form.get("block_id", "")
        maps_dir = app.layers_dir / project / "maps"
        maps_dir.mkdir(parents=True, exist_ok=True)
        out_path = maps_dir / f"resource_map_{block_id}_{dt.datetime.now():%Y%m%d_%H%M%S}.png"
        try:
            generate_resource_map(repo, project, block_id, app.layers_dir, out_path)
            flash(f"Generated {out_path.name}.", "success")
        except GisError as exc:
            flash(f"Could not generate the map: {exc}", "error")
        except ImportError as exc:
            flash(_import_error_message("GIS Maps", exc), "error")
        return redirect(url_for("gis_page", project=project))

    @app.route("/gis/maps/<project>/<path:filename>")
    def gis_map_file(project: str, filename: str):
        return send_from_directory(app.layers_dir / project / "maps", filename)

    # ------------------------------------------------------------------
    # Live pit-location map -- Leaflet + (when reachable) a Google
    # Satellite basemap. Pure-Python UTM->WGS84 (core.gis.utm_to_wgs84),
    # no geopandas/pyproj -- the one Module 6 feature that works on
    # Android too. The basemap imagery itself always needs internet
    # (satellite tiles cannot be bundled offline at any size); with none,
    # the page still renders every pit marker and the property boundary
    # on a plain background. See docs/GIS_MAPPING.md.
    # ------------------------------------------------------------------

    @app.route("/map")
    def live_map_page():
        """Multiple initialised, coordinate-logged projects can be
        selected at once (`?project=A&project=B`, repeated query args) --
        the user's own explicit requirement. Only projects with at
        least one logged pit are offered, since there is nothing to
        plot and nothing to auto-detect a CRS from otherwise."""
        all_projects = [r["name"] for r in repo.list_projects()]
        logged_pit_projects = {p.project for p in repo.list_pits()}
        selectable = [p for p in all_projects if p in logged_pit_projects]
        selected = [p for p in request.args.getlist("project") if p in selectable]
        if not selected and selectable:
            selected = [selectable[0]]
        return render_template(
            "live_map.html",
            projects=selectable,
            selected_projects=selected,
            grade_breaks=DEFAULT_GRADE_BREAKS_G_M3,
            grade_colors=GRADE_CLASS_COLORS,
            purpose_colors=PURPOSE_OUTLINE_COLORS,
        )

    def _raster_footprint_wgs84(layer):
        """The raster's own extent, reprojected to WGS84, as a plain
        rectangle GeoJSON geometry -- Leaflet cannot render an arbitrary
        GeoTIFF's own pixels without a tile server (not attempted here;
        see docs/GIS_MAPPING.md), but at minimum a geologist should see
        WHERE on the map an uploaded raster covers, with a visible,
        halo-contrasted outline like every other layer, rather than the
        raster being completely invisible on this page. Returns None on
        any read failure, same degrade-gracefully convention as
        `_read_layer_as_wgs84`."""
        try:
            import rasterio
            from rasterio.warp import transform_bounds

            with rasterio.open(app.layers_dir / layer.file_path) as src:
                if src.crs is None:
                    return None
                west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            return {
                "type": "Polygon",
                "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
            }
        except Exception:
            return None

    @app.route("/map/<project>.geojson")
    def live_map_data(project: str):
        """One project's pits plus every one of its own uploaded GIS
        layers (not just the boundary -- a real gap this used to have:
        geology/contour/block/other-purpose layers were never shown on
        this page at all), as WGS84 GeoJSON. Each vector layer's own
        features carry a `class_index` property into a matching entry
        in the response's own top-level `layers` list -- the live-map
        equivalent of `core.mapping.pick_layer_symbology`'s graduated/
        categorical styling plan for the static maps, computed the
        exact same way, so the two stay visually consistent. Pit points
        keep their own existing grade-based colouring untouched. The
        project's CRS is used if explicitly set, else the same
        auto-detection agent `_suggested_epsg` uses -- transiently, for
        this view only; never silently persisted to projects.epsg_code
        without the geologist confirming it on the GIS Maps page."""
        epsg_code = repo.get_project_epsg_code(project) or _suggested_epsg(project)
        features = []
        layers_meta = []
        if epsg_code is not None:
            try:
                zone, northern = epsg_to_utm_zone(epsg_code)
                for pit in repo.list_pits():
                    if pit.project != project:
                        continue
                    lon, lat = utm_to_wgs84(pit.easting, pit.northing, zone, northern)
                    _, block_grade, _ = repo.get_pit_aggregates(pit.pit_id)
                    features.append(
                        {
                            "type": "Feature",
                            "geometry": {"type": "Point", "coordinates": [lon, lat]},
                            "properties": {
                                "pit_id": pit.pit_id, "project": project,
                                "grade_g_m3": block_grade, "status": pit.status,
                            },
                        }
                    )
                # Every uploaded layer, any purpose -- vector layers get
                # real attribute-based symbology (or the layer's own
                # purpose colour if nothing looks stylable); raster
                # layers get a footprint outline only (see
                # _raster_footprint_wgs84's own docstring). This DOES
                # need geopandas/rasterio for the vector/raster reads
                # respectively, so each is wrapped to degrade gracefully
                # (skip just that one layer) rather than crash where
                # geopandas isn't importable, or a file can't be read.
                for layer in repo.list_gis_layers(project):
                    if layer.kind == "raster":
                        footprint = _raster_footprint_wgs84(layer)
                        if footprint is None:
                            continue
                        layers_meta.append({
                            "layer_id": layer.id, "display_name": layer.display_name, "purpose": layer.purpose,
                            "geometry_type": "Polygon", "is_raster_footprint": True,
                            "symbology": {"kind": "fallback", "field": None, "entries": []},
                        })
                        features.append({
                            "type": "Feature", "geometry": footprint,
                            "properties": {"layer_id": layer.id, "layer": layer.display_name, "project": project, "class_index": -1},
                        })
                        continue

                    gdf = _read_layer_as_wgs84(layer)
                    if gdf is None:
                        continue
                    plan = pick_layer_symbology(gdf)
                    layers_meta.append({
                        "layer_id": layer.id, "display_name": layer.display_name, "purpose": layer.purpose,
                        "geometry_type": layer.geometry_type,
                        "symbology": {
                            "kind": plan.kind, "field": plan.field,
                            "entries": [{"label": e.label, "color": e.color} for e in plan.entries],
                        },
                    })
                    for i, geom in enumerate(gdf.geometry):
                        features.append(
                            {
                                "type": "Feature", "geometry": geom.__geo_interface__,
                                "properties": {
                                    "layer_id": layer.id, "layer": layer.display_name, "project": project,
                                    "class_index": plan.class_index[i] if i < len(plan.class_index) else -1,
                                },
                            }
                        )
            except GisError:
                pass
        return {"type": "FeatureCollection", "features": features, "layers": layers_meta}

    # ------------------------------------------------------------------
    # Module 7 -- BI dashboard (donut/trend/spider/KPI/3D). Plotly is
    # pure Python: this runs on Android too, unlike Module 6 above.
    # ------------------------------------------------------------------

    @app.route("/analytics")
    def analytics_page():
        """The time slicer's own drill-down: `?from=...&to=...` (both
        ISO dates) scopes every number on this page to one coarser
        period's own real calendar range -- set by clicking a period
        row below, never typed by hand, though the URL is a real,
        bookmarkable/shareable one, same as `live_map_page`'s own
        `?project=A&project=B` convention. `drill_from`/`drill_label`
        (the breadcrumb) and a "View full history" link are always
        shown together with a drilled-down view, so a geologist is
        never left with no way back up to the overview -- the same
        "never trap the user" care `drillhole_3d_page`'s own pit-count
        cap already applies for a different real freeze risk."""
        project = _current_project()

        granularity = request.args.get("granularity", "month")
        if granularity not in GRANULARITIES:
            granularity = "month"
        pivot_value = request.args.get("pivot_value", "pits_logged")
        if pivot_value not in ("pits_logged", "washed_volume_m3"):
            pivot_value = "pits_logged"

        date_from = date_to = None
        drill_label = None
        try:
            if request.args.get("from"):
                date_from = dt.date.fromisoformat(request.args["from"])
            if request.args.get("to"):
                date_to = dt.date.fromisoformat(request.args["to"])
        except ValueError:
            date_from = date_to = None  # a malformed/hand-edited URL just falls back to the full history, never 500s
        if date_from and date_to:
            drill_label = f"{date_from.isoformat()} to {date_to.isoformat()}"

        analytics_filter, shape_filter_error = _parse_analytics_filter(date_from, date_to)

        # Feature 8: a saved subset's own stored conditions replace the
        # page's own date/shape/grade query args wholesale when chosen
        # -- the same "pick a saved filter, the whole filter changes"
        # behaviour GeoChem Explorer's own Saved Filters/date phases
        # have, not a partial merge with whatever was already in the URL.
        saved_filter_id = request.args.get("saved_filter", type=int)
        if saved_filter_id is not None:
            saved_row = repo.get_analytics_filter(saved_filter_id)
            if saved_row is not None and saved_row["project"] == project:
                analytics_filter = AnalyticsFilter(
                    date_from=dt.date.fromisoformat(saved_row["date_from"]) if saved_row["date_from"] else None,
                    date_to=dt.date.fromisoformat(saved_row["date_to"]) if saved_row["date_to"] else None,
                    shape_kind=saved_row["shape_kind"], shape_id=saved_row["shape_id"],
                    grade_min=saved_row["grade_min"], grade_max=saved_row["grade_max"],
                )
                date_from, date_to = analytics_filter.date_from, analytics_filter.date_to
                drill_label = (
                    f"{date_from.isoformat()} to {date_to.isoformat()} (subset: {saved_row['name']!r})"
                    if date_from and date_to else f"subset: {saved_row['name']!r}"
                )
            else:
                flash("That saved filter no longer exists.", "error")

        pit_ids = None
        if project:
            try:
                pit_ids = [p.pit_id for p in filter_pits(repo, project, analytics_filter, layers_dir=app.layers_dir)]
            except ImportError as exc:
                flash(_import_error_message("The shape-scoped Analytics filter", exc), "error")
                pit_ids = None  # fall back to the unfiltered view rather than 500ing
        if shape_filter_error:
            flash(shape_filter_error, "error")

        fragments = render_dashboard_fragments(repo, project, pit_ids) if project else []
        from core.insights import analytics_kpis, render_insight_fragments

        insight_fragments = render_insight_fragments(repo, project, pit_ids) if project else []
        kpis = analytics_kpis(repo, project, pit_ids) if project else None
        period_rows = aggregate_by_period(repo, project, granularity, date_from, date_to, pit_ids) if project else []
        comparisons = compare_consecutive_periods(period_rows)
        current_comparisons = current_period_comparison(period_rows)
        pivot_periods, pivot_loggers, pivot_table = (
            build_pivot_table(
                repo, project, granularity, value=pivot_value, date_from=date_from, date_to=date_to, pit_ids=pit_ids
            )
            if project else ([], [], {})
        )

        # The shape/grade filter's own query-string encoding, reused on
        # every link this page builds (drill-down, "view full history",
        # CSV export) so following one of them never silently drops the
        # filter a geologist had applied.
        filter_query_args: dict[str, str | float] = {}
        if analytics_filter.shape_kind != "none":
            filter_query_args["shape"] = f"{analytics_filter.shape_kind}:{analytics_filter.shape_id or ''}"
        if analytics_filter.grade_min is not None:
            filter_query_args["grade_min"] = analytics_filter.grade_min
        if analytics_filter.grade_max is not None:
            filter_query_args["grade_max"] = analytics_filter.grade_max

        csv_link_args = dict(filter_query_args)
        if date_from:
            csv_link_args["from"] = date_from.isoformat()
        if date_to:
            csv_link_args["to"] = date_to.isoformat()

        next_finer = NEXT_FINER[granularity]
        drill_urls: dict[str, str] = {}
        if next_finer and project:
            for row in period_rows:
                start, end = period_bounds(row.period, granularity)
                drill_urls[row.period] = url_for(
                    "analytics_page", project=project, granularity=next_finer,
                    **{"from": start.isoformat(), "to": end.isoformat()}, **filter_query_args,
                )

        return render_template(
            "analytics.html",
            projects=[r["name"] for r in repo.list_projects()], project=project, fragments=fragments,
            insight_fragments=insight_fragments, kpis=kpis,
            granularities=GRANULARITIES, granularity_labels=GRANULARITY_LABELS, granularity=granularity,
            period_rows=period_rows, comparisons=comparisons, current_comparisons=current_comparisons,
            metric_labels=METRIC_LABELS,
            pivot_periods=pivot_periods, pivot_loggers=pivot_loggers, pivot_table=pivot_table,
            pivot_value=pivot_value, drill_urls=drill_urls, drill_label=drill_label,
            shape_value=f"{analytics_filter.shape_kind}:{analytics_filter.shape_id or ''}",
            grade_min=analytics_filter.grade_min, grade_max=analytics_filter.grade_max,
            project_blocks=_project_blocks(project) if project else [],
            project_polygon_layers=_project_polygon_layers(project) if project else [],
            project_shells=_project_shells(project) if project else [],
            saved_filters=repo.list_analytics_filters(project) if project else [],
            saved_filter_id=saved_filter_id,
            filter_from=date_from.isoformat() if date_from else "", filter_to=date_to.isoformat() if date_to else "",
            filter_query_args=filter_query_args, csv_link_args=csv_link_args,
        )

    @app.route("/projects/<project_name>/analytics/filters", methods=["POST"])
    def analytics_save_filter(project_name: str):
        """Feature 8: names and saves the filter the geologist is
        currently looking at, as hidden fields on its own small form --
        the exact same shape/grade_min/grade_max encoding the page's own
        query string already uses, carried here as POST form fields
        instead so saving never re-triggers the page's own GET (and
        therefore never risks resetting anything the first "whitelist-
        and-silently-fall-back" parse would otherwise clear)."""
        name = request.form.get("name", "").strip()
        if not name:
            flash("A name is required to save a filter.", "error")
            return redirect(url_for("analytics_page", project=project_name))

        date_from = date_to = None
        try:
            if request.form.get("from"):
                date_from = dt.date.fromisoformat(request.form["from"])
            if request.form.get("to"):
                date_to = dt.date.fromisoformat(request.form["to"])
        except ValueError:
            date_from = date_to = None

        f, error = _parse_analytics_filter(date_from, date_to, source=request.form)
        if error:
            flash(error, "error")
        repo.save_analytics_filter(project_name, name, f)
        flash(f"Saved the current filter as {name!r}.", "success")
        return redirect(url_for("analytics_page", project=project_name))

    @app.route("/projects/<project_name>/analytics/filters/<int:filter_id>/delete", methods=["POST"])
    def analytics_delete_filter(project_name: str, filter_id: int):
        repo.delete_analytics_filter(filter_id)
        flash("Removed the saved filter.", "success")
        return redirect(url_for("analytics_page", project=project_name))

    @app.route("/analytics/export.csv")
    def analytics_export_csv():
        """Self-proposed addition (not asked for outright, but a quick,
        low-risk, high-value extension of the time-slicer/pivot-table
        work the user did ask for): the period-by-period table and the
        pivot table, as one real CSV, openable directly in Excel/
        Sheets -- the same numbers the page itself shows, not a
        separate recomputation."""
        project = _current_project()
        if project is None:
            return Response("", mimetype="text/csv")
        granularity = request.args.get("granularity", "month")
        if granularity not in GRANULARITIES:
            granularity = "month"
        pivot_value = request.args.get("pivot_value", "pits_logged")
        if pivot_value not in ("pits_logged", "washed_volume_m3"):
            pivot_value = "pits_logged"
        date_from = date_to = None
        try:
            if request.args.get("from"):
                date_from = dt.date.fromisoformat(request.args["from"])
            if request.args.get("to"):
                date_to = dt.date.fromisoformat(request.args["to"])
        except ValueError:
            date_from = date_to = None

        analytics_filter, _ = _parse_analytics_filter(date_from, date_to)
        try:
            pit_ids = [p.pit_id for p in filter_pits(repo, project, analytics_filter, layers_dir=app.layers_dir)]
        except ImportError:
            pit_ids = None  # same graceful fallback as the page itself -- the export still downloads

        period_rows = aggregate_by_period(repo, project, granularity, date_from, date_to, pit_ids)
        pivot_periods, pivot_loggers, pivot_table = build_pivot_table(
            repo, project, granularity, value=pivot_value, date_from=date_from, date_to=date_to, pit_ids=pit_ids
        )

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([f"{GRANULARITY_LABELS[granularity]} period-by-period -- {project}"])
        writer.writerow(["Period", "Pits logged", "% fully assayed", "Avg grade (g/m³)", "Volume washed (m³)"])
        for r in period_rows:
            writer.writerow([r.period, r.pits_logged, f"{r.pct_fully_assayed:.1f}", f"{r.avg_grade_g_m3:.4f}", f"{r.washed_volume_m3:.2f}"])
        writer.writerow([])
        writer.writerow([f"Pivot table: {GRANULARITY_LABELS[granularity]} period x Logger -- {pivot_value}"])
        writer.writerow(["Period", *pivot_loggers, "Total"])
        for period in pivot_periods:
            row = pivot_table.get(period, {})
            values = [row.get(logger, 0) for logger in pivot_loggers]
            writer.writerow([period, *[f"{v:.2f}" for v in values], f"{sum(values):.2f}"])

        filename = f"{project}_{granularity}_analytics.csv".replace(" ", "_")
        return Response(
            buf.getvalue(), mimetype="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # ------------------------------------------------------------------
    # Transparency: the known-defects doc, rendered in-app, not buried.
    # ------------------------------------------------------------------

    @app.route("/data-issues")
    def data_issues():
        doc_path = Path(__file__).resolve().parent.parent / "docs" / "DATA_ISSUES.md"
        text = doc_path.read_text() if doc_path.exists() else "No data issues documented yet."
        return render_template("data_issues.html", text=text)

    # ------------------------------------------------------------------
    # Alluvial Prospectivity Mapping: a standalone module (its own
    # package, alluvial_prospectivity/, beside this one) mounted at
    # /alluvial-prospectivity, with its own "Prospectivity" menu; the same
    # package also mounts Hard Rock Gold Prospectivity Mapping (same engine
    # and layers, hard-rock heuristics, medium/high terrain only) at
    # /hardrock-prospectivity, with its data in hardrock_prospectivity/. It is
    # Desktop-only, like Module 6's GIS stack: it needs numpy, scikit-learn,
    # SciPy and the GDAL wheels, none of which the Android build ships, and
    # android/app/build.gradle does not copy the package at all. Hence the
    # ImportError guard: without the module the rest of the app is unchanged.
    # Its projects, layers and runs live beside the GIS layers folder
    # (~/.fieldcapture/alluvial_prospectivity on the desktop build).
    # ------------------------------------------------------------------
    # init_app() imports its numpy/scikit-learn engine before it registers
    # anything, so an ImportError from either line leaves the app untouched.
    try:
        from alluvial_prospectivity import init_app as _init_alluvial_prospectivity
        _init_alluvial_prospectivity(app, data_dir=Path(app.layers_dir).parent / "alluvial_prospectivity")
        app.alluvial_prospectivity = True
    except ImportError:
        app.alluvial_prospectivity = False

    from webapp import errors as _errors
    from webapp import mre_extra

    _errors.register(app, Path(app.layers_dir).parent / "logs")

    mre_extra.register(app, repo, _import_error_message)
    from webapp import gis_extra
    gis_extra.register(app, repo, _current_project, _import_error_message)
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
