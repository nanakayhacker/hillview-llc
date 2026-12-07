"""Routes for the Geospatial MRE additions: live variography, estimation settings, 2D flattened plans and
grade-tonnage/swath validation, report figures, and drillhole cross-sections.

Registered from webapp/app.py's create_app(). Every numpy/geopandas-backed module is imported inside the view
functions, never at module level, so importing webapp.app stays safe on Android (see
tests/test_android_import_safety.py)."""
from __future__ import annotations

import datetime as dt
import io
import json
import math

from flask import abort, flash, jsonify, redirect, render_template, request, send_file, url_for

from core.gis import GisError


def _f(name, default=None, lo=None, hi=None, src=None):
    src = src if src is not None else request.args
    v = src.get(name)
    if v in (None, ""):
        return default
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    if lo is not None:
        x = max(lo, x)
    if hi is not None:
        x = min(hi, x)
    return x


def _boundary_rings(layer, layers_dir, epsg):
    """Exterior rings of a boundary polygon layer in the project CRS, for drawing on plans."""
    try:
        from core.mre_geospatial import _boundary_geometry
        geom = _boundary_geometry(layer, layers_dir, epsg)
    except Exception:  # noqa: BLE001 -- the outline is decoration; plans still render without it
        return []
    polys = getattr(geom, "geoms", [geom])
    return [list(p.exterior.coords) for p in polys if hasattr(p, "exterior")]


def register(app, repo, import_error_message):
    def _target(target_id):
        t = repo.get_mre_target(target_id)
        if t is None:
            abort(404)
        return t, repo.get_gis_layer(t.boundary_layer_id)

    def _comps(target, layer, flatten):
        from core.mre_geospatial import target_composites
        return target_composites(repo, target, layer, app.layers_dir, flatten)

    def _settings(target_id):
        from core.block_model import EstimationSettings
        return EstimationSettings.from_dict(repo.get_mre_target_settings(target_id).get("estimation"))

    def _exp_settings(src, comps, model):
        from core.variography import mean_nearest_pit_spacing
        import numpy as np

        spacing = mean_nearest_pit_spacing(comps) or 20.0
        med_len = float(np.median(comps.length)) if comps.n else 1.0
        return dict(
            azimuth=_f("azimuth", model.azimuth if model else 0.0, 0, 180, src) % 180,
            lag=_f("lag", round(spacing, 1), 0.5, 1000, src),
            n_lags=int(_f("n_lags", 10, 3, 40, src)),
            angle_tol=_f("angle_tol", 22.5, 2, 90, src),
            bandwidth=_f("bandwidth", None, 0.5, 5000, src),
            vertical_tol=_f("vertical_tol", max(med_len, 0.5), 0.05, 100, src),
            downhole_lag=_f("downhole_lag", med_len, 0.05, 50, src),
            decluster_cell=_f("decluster_cell", 0.0, 0, 5000, src),
        )

    def _experimental(comps, s):
        from core.variography import experimental_set
        return experimental_set(comps, s["azimuth"], s["lag"], s["n_lags"], s["angle_tol"], s["bandwidth"],
                                s["vertical_tol"], s["downhole_lag"], s["decluster_cell"])

    # ------------------------------------------------------------------------------- variography
    @app.route("/mre-targets/<target_id>/variography")
    def mre_variography(target_id):
        target, layer = _target(target_id)
        try:
            from core.variography import Variogram3D, auto_fit
            est = _settings(target_id)
            flatten = request.args.get("flatten", est.flatten)
            if flatten not in ("surface", "none"):
                flatten = "surface"
            pits, samples, comps = _comps(target, layer, flatten)
        except (GisError, ImportError) as exc:
            flash(f"Variography is not available: {exc}" if isinstance(exc, GisError)
                  else import_error_message("Variography", exc), "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        if comps.n < 2:
            flash(f"Only {comps.n} composite(s) fall inside this target's boundary and significant intercepts -- "
                  "variography needs at least 2 (realistically 30 or more).", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        saved = repo.get_mre_target_settings(target_id).get("variogram") or {}
        if saved.get("model") and saved.get("model", {}).get("flatten", "surface") == flatten:
            model = Variogram3D.from_dict(saved["model"])
            source = "saved"
        else:
            model, _ = auto_fit(comps, kind=target.variogram_model_choice, decluster_cell_m=target.block_size_m)
            source = "automatic fit (not saved yet)"
        s = _exp_settings(dict(saved.get("experimental") or {}, **request.args.to_dict()), comps, model)
        s["flatten"] = flatten
        exp = _experimental(comps, s)
        return render_template(
            "mre_variography.html", target=target, model=model.to_dict(), exp=exp, settings=s, source=source,
            saved=saved, n_pits=len(pits), estimation=est.to_dict(),
        )

    @app.route("/mre-targets/<target_id>/variography/data.json")
    def mre_variography_data(target_id):
        target, layer = _target(target_id)
        flatten = request.args.get("flatten", "surface")
        pits, samples, comps = _comps(target, layer, flatten if flatten in ("surface", "none") else "surface")
        s = _exp_settings(request.args, comps, None)
        s["flatten"] = comps.flatten
        return jsonify(_experimental(comps, s))

    @app.route("/mre-targets/<target_id>/variography/fit.json", methods=["POST"])
    def mre_variography_fit(target_id):
        from core.variography import MODEL_TYPES, auto_fit
        target, layer = _target(target_id)
        body = request.get_json(silent=True) or {}
        flatten = body.get("flatten", "surface")
        pits, samples, comps = _comps(target, layer, flatten if flatten in ("surface", "none") else "surface")
        s = _exp_settings({k: v for k, v in body.items() if v is not None}, comps, None)
        kind = body.get("type") if body.get("type") in MODEL_TYPES else "spherical"
        model, info = auto_fit(comps, kind=kind, lag_m=s["lag"], n_lags=s["n_lags"], vertical_tol_m=s["vertical_tol"],
                               decluster_cell_m=s["decluster_cell"],
                               azimuth=s["azimuth"] if body.get("keep_azimuth") else None,
                               angle_tol_deg=s["angle_tol"], bandwidth_m=s["bandwidth"])
        s["azimuth"] = model.azimuth
        s["flatten"] = comps.flatten
        return jsonify(dict(model=model.to_dict(), exp=_experimental(comps, s), settings=s))

    @app.route("/mre-targets/<target_id>/variography/save", methods=["POST"])
    def mre_variography_save(target_id):
        from core.variography import Variogram3D
        _target(target_id)
        body = request.get_json(silent=True) or {}
        try:
            model = Variogram3D.from_dict(body.get("model") or {})
        except (TypeError, ValueError) as exc:
            return jsonify(dict(ok=False, errors=[str(exc)])), 400
        model.source = "live"
        errs = model.validate()
        if errs:
            return jsonify(dict(ok=False, errors=errs)), 400
        exp_settings = body.get("settings") or {}
        model.flatten = exp_settings.get("flatten", model.flatten)
        repo.update_mre_target_settings(target_id, variogram=dict(
            model=model.to_dict(), use=True, experimental=exp_settings,
            saved_at=dt.datetime.now().isoformat(timespec="seconds")))
        est = _settings(target_id)
        if est.flatten != model.flatten:
            d = est.to_dict()
            d["flatten"] = model.flatten
            repo.update_mre_target_settings(target_id, estimation=d)
        return jsonify(dict(ok=True, model=model.to_dict()))

    @app.route("/mre-targets/<target_id>/variography/reset", methods=["POST"])
    def mre_variography_reset(target_id):
        _target(target_id)
        repo.update_mre_target_settings(target_id, variogram=None)
        flash("Saved variogram removed: the next estimate fits one automatically.", "success")
        return redirect(url_for("mre_target_detail", target_id=target_id))

    # ---------------------------------------------------------------------- estimation settings
    @app.route("/mre-targets/<target_id>/estimation-settings", methods=["POST"])
    def mre_estimation_settings(target_id):
        from core.block_model import EstimationSettings
        _target(target_id)
        f = request.form
        d = _settings(target_id).to_dict()
        for k in ("block_height_m", "pass2_factor", "measured_min_slope", "measured_min_efficiency",
                  "indicated_min_slope"):
            if f.get(k) not in (None, ""):
                d[k] = f.get(k)
        for k in ("min_samples", "max_samples", "max_per_hole", "min_holes", "measured_min_holes",
                  "indicated_min_holes"):
            if f.get(k) not in (None, ""):
                d[k] = f.get(k)
        if f.get("flatten") in ("surface", "none"):
            d["flatten"] = f.get("flatten")
        if f.get("disc_x"):
            d["discretisation"] = [f.get("disc_x"), f.get("disc_y") or 1, f.get("disc_z") or 1]
        try:
            s = EstimationSettings.from_dict(d)
        except (TypeError, ValueError) as exc:
            flash(f"Invalid estimation setting: {exc}", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        errs = s.validate()
        if errs:
            flash("Estimation settings not saved: " + "; ".join(errs), "error")
        else:
            repo.update_mre_target_settings(target_id, estimation=s.to_dict())
            flash("Estimation settings saved. Re-run the estimation to apply them.", "success")
        return redirect(url_for("mre_target_detail", target_id=target_id))

    # ------------------------------------------------------------------------ plans and validation
    @app.route("/mre-targets/<target_id>/plans")
    def mre_plans(target_id):
        target, layer = _target(target_id)
        blocks = repo.get_mre_target_blocks(target_id)
        if not blocks:
            flash(f"Target {target_id!r} has not been estimated yet.", "error")
            return redirect(url_for("mre_target_detail", target_id=target_id))
        import plotly.io as pio

        from core import mre_plots as P
        from core.mre_geospatial import aggregate_columns

        value = request.args.get("value", "accumulation")
        if value not in P.PLAN_VALUES:
            value = "accumulation"
        cutoff = _f("cutoff", 0.0, 0, 1000)
        epsg = repo.get_project_epsg_code(target.project)
        rings = _boundary_rings(layer, app.layers_dir, epsg) if layer else []
        est = _settings(target_id)
        try:
            pits, samples, comps = _comps(target, layer, est.flatten)
        except (GisError, ImportError):
            pits, comps = [], None
        collars = [(p.pit_id, p.easting, p.northing) for p in pits]
        cols = aggregate_columns(blocks, cutoff)
        plan = pio.to_html(P.plan_figure(cols, value, collars, rings,
                                         title=f"{P.PLAN_VALUES[value][0]}, blocks ≥ {cutoff:g} g/m³ (flattened to 2D)"),
                           include_plotlyjs=False, full_html=False, div_id="plan-chart")
        levels = P.level_depths(blocks)
        level = _f("level", levels[0] if levels else 0.0)
        if levels:
            level = min(levels, key=lambda v: abs(v - level))
        level_html = pio.to_html(P.level_plan_figure(blocks, level, collars, rings), include_plotlyjs=False,
                                 full_html=False, div_id="level-chart") if levels else None
        gt = P.grade_tonnage(blocks)
        gt_html = pio.to_html(P.grade_tonnage_figure(gt), include_plotlyjs=False, full_html=False, div_id="gt-chart")
        sw = {}
        if comps is not None:
            width = max(target.block_size_m * 2, 10.0)
            sw = {a: P.swath(blocks, comps, a, width if a != "depth" else est.block_height_m)
                  for a in ("easting", "northing", "depth")}
        sw_html = pio.to_html(P.swath_figure(sw), include_plotlyjs=False, full_html=False, div_id="swath-chart") if sw else None
        run = repo.get_mre_target_settings(target_id).get("run") or {}
        return render_template("mre_plans.html", target=target, plan=plan, value=value, values=P.PLAN_VALUES,
                               cutoff=cutoff, levels=levels, level=level, level_html=level_html, gt=gt, gt_html=gt_html,
                               sw_html=sw_html, n_cols=len(cols), run=run)

    @app.route("/mre-targets/<target_id>/figures/<name>.png")
    def mre_figure_png(target_id, name):
        target, layer = _target(target_id)
        figs = report_figures(repo, target, layer, app.layers_dir, only=name)
        if name not in figs:
            abort(404)
        return send_file(figs[name], mimetype="image/png", as_attachment=request.args.get("download") == "1",
                         download_name=f"{target_id}_{name}.png")

    # -------------------------------------------------------------------------------- sections
    def _section_request(pits):
        from core.drillhole_sections import Section, auto_section, section_from_centre, section_series

        hw = _f("half_width", None, 0.5, 2000)
        x1, y1, x2, y2 = (_f(k) for k in ("x1", "y1", "x2", "y2"))
        if None not in (x1, y1, x2, y2) and math.hypot(x2 - x1, y2 - y1) > 1:
            base = Section("A", (x1, y1), (x2, y2), hw or 10.0)
        else:
            az = _f("azimuth", 90.0, 0, 360)
            base = auto_section(pits, az, hw)
            if base is None:
                return None, [], 0
            if _f("length"):
                c = ((base.start[0] + base.end[0]) / 2, (base.start[1] + base.end[1]) / 2)
                base = section_from_centre("A", c[0], c[1], az, _f("length", 100, 5, 50000), base.half_width)
        count = int(_f("count", 1, 1, 60))
        spacing = _f("spacing", max(base.half_width * 2, 10.0), 0.5, 10000)
        series = section_series(base, spacing, count)
        idx = int(_f("idx", 0, 0, len(series) - 1))
        return base, series, idx

    def _section_context():
        companies = [r["name"] for r in repo.list_companies()]
        projects = [r["name"] for r in repo.list_projects()]
        project = request.args.get("project")
        if project not in projects:
            project = projects[0] if projects else None
        pits = [p for p in repo.list_pits() if p.project == project] if project else []
        targets = repo.list_mre_targets(project) if project else []
        target = None
        tid = request.args.get("target")
        if tid:
            target = next((t for t in targets if t.target_id == tid), None)
        blocks = repo.get_mre_target_blocks(target.target_id) if target else []
        radius = target.max_search_radius_m if target else None
        return companies, projects, project, pits, targets, target, blocks, radius

    @app.route("/drillhole-sections")
    def drillhole_sections_page():
        companies, projects, project, pits, targets, target, blocks, radius = _section_context()
        ctx = dict(projects=projects, project=project, targets=targets, target=target, args=request.args,
                   n_pits=len(pits), section=None, series=[], idx=0, plan_html=None, section_html=None,
                   view3d_html=None, holes=[])
        if not pits:
            return render_template("drillhole_sections.html", **ctx)
        try:
            import plotly.io as pio

            from core import drillhole_sections as S
        except ImportError as exc:
            flash(import_error_message("Drillhole sections", exc), "error")
            return render_template("drillhole_sections.html", **ctx)
        base, series, idx = _section_request(pits)
        sec = series[idx]
        color_by = request.args.get("color_by", "lithology")
        if color_by not in ("lithology", "grade"):
            color_by = "lithology"
        flattened = request.args.get("flattened") == "1"
        ve = _f("ve", None, 1, 100)
        rings = []
        if target is not None:
            layer = repo.get_gis_layer(target.boundary_layer_id)
            epsg = repo.get_project_epsg_code(project)
            if layer and epsg:
                rings = _boundary_rings(layer, app.layers_dir, epsg)
        sd = S.build_section(repo, pits, sec, blocks, domain_radius=radius or 25.0)
        auto_ve = S.auto_exaggeration(sd)
        ve = ve or auto_ve
        ctx["auto_ve"] = auto_ve
        ctx.update(section=sec, series=series, idx=idx, color_by=color_by, flattened=flattened, ve=ve,
                   holes=sd.holes)
        ctx["plan_html"] = pio.to_html(S.plan_figure(pits, series, idx, rings), include_plotlyjs=False,
                                       full_html=False, div_id="section-plan")
        ctx["section_html"] = pio.to_html(S.section_figure(sd, color_by, flattened, ve), include_plotlyjs=False,
                                          full_html=False, div_id="section-chart")
        if request.args.get("view3d", "1") == "1":
            ctx["view3d_html"] = pio.to_html(_section_3d(pits, sec, blocks, color_by), include_plotlyjs=False,
                                             full_html=False, div_id="section-3d")
        return render_template("drillhole_sections.html", **ctx)

    def _section_3d(pits, sec, blocks, color_by):
        from core import mre_plots as P

        inside = [p for p in pits if sec.contains(p.easting, p.northing)]
        if blocks:
            dh = P.drillholes_for_pits(repo, inside)
            return P.block_model_3d(blocks, color_by="grade", drillholes=dh, section=sec,
                                    title=f"Section {sec.name} slab in 3D: blocks and pits within ±{sec.half_width:g} m")
        from core.drillhole_3d import build_drillhole_3d
        import plotly.graph_objects as go

        fig = build_drillhole_3d(repo, [p.pit_id for p in inside], color_by=color_by)
        if inside:
            zs = [p.rl for p in inside] + [p.rl - (max((iv.to_m for iv in repo.get_intervals(p.pit_id)), default=0))
                                           for p in inside]
            (x1, y1), (x2, y2) = sec.start, sec.end
            fig.add_trace(go.Mesh3d(x=[x1, x2, x2, x1], y=[y1, y2, y2, y1], z=[min(zs) - 1] * 2 + [max(zs) + 1] * 2,
                                    i=[0, 0], j=[1, 2], k=[2, 3], color="#1f78b4", opacity=0.18,
                                    name=f"Section {sec.name}", showlegend=True, hoverinfo="skip"))
        fig.update_layout(height=620, title=f"Section {sec.name} in 3D: {len(inside)} pits within ±{sec.half_width:g} m")
        return fig

    @app.route("/drillhole-sections/export.<fmt>")
    def drillhole_sections_export(fmt):
        if fmt not in ("pdf", "png"):
            abort(404)
        companies, projects, project, pits, targets, target, blocks, radius = _section_context()
        if not pits:
            abort(404)
        from core import drillhole_sections as S

        base, series, idx = _section_request(pits)
        color_by = request.args.get("color_by", "lithology")
        flattened = request.args.get("flattened") == "1"
        ve = _f("ve", None, 1, 100)
        buf = io.BytesIO()
        if fmt == "png":
            sd = S.build_section(repo, pits, series[idx], blocks, domain_radius=radius or 25.0)
            import tempfile
            from pathlib import Path
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "s.png"
                S.section_png(sd, p, color_by, flattened, ve or S.auto_exaggeration(sd))
                buf.write(p.read_bytes())
            name = f"section_{series[idx].name}.png"
            mime = "image/png"
        else:
            sds = [S.build_section(repo, pits, s, blocks, domain_radius=radius or 25.0) for s in series]
            S.series_pdf(sds, pits, buf, color_by, flattened, ve or (S.auto_exaggeration(sds[0]) if sds else 5.0))
            name = f"sections_{project}.pdf".replace(" ", "_")
            mime = "application/pdf"
        buf.seek(0)
        return send_file(buf, mimetype=mime, as_attachment=True, download_name=name)


def report_figures(repo, target, layer, layers_dir, only: str | None = None) -> dict:
    """PNG figures of a target for the reports and the figure downloads: variography panel, 3D block model,
    2D plans (accumulation, grade, thickness, classification), grade-tonnage curve, swath plots and a long and a
    cross section through the model (along and across the major direction)."""
    from pathlib import Path

    from core import drillhole_sections as S
    from core import mre_plots as P
    from core.block_model import EstimationSettings
    from core.mre_geospatial import aggregate_columns, target_composites
    from core.variography import Variogram3D, experimental_set, mean_nearest_pit_spacing

    blocks = repo.get_mre_target_blocks(target.target_id)
    out_dir = Path(layers_dir) / target.project / "mre_figures" / target.target_id
    out_dir.mkdir(parents=True, exist_ok=True)
    stored = repo.get_mre_target_settings(target.target_id)
    est = EstimationSettings.from_dict(stored.get("estimation"))
    want = (lambda n: only is None or only == n)
    figs = {}
    pits, samples, comps = target_composites(repo, target, layer, layers_dir, est.flatten)
    epsg = repo.get_project_epsg_code(target.project)
    rings = _boundary_rings(layer, Path(layers_dir), epsg) if layer and epsg else []
    collars = [(p.pit_id, p.easting, p.northing) for p in pits]
    run = stored.get("run") or {}
    vario = run.get("variogram") or (stored.get("variogram") or {}).get("model")
    if vario and comps.n >= 2 and want("variography"):
        model = Variogram3D.from_dict(vario)
        import numpy as np
        exp_s = (stored.get("variogram") or {}).get("experimental") or {}
        lag = float(exp_s.get("lag") or round(mean_nearest_pit_spacing(comps) or 20.0, 1))
        med = float(np.median(comps.length))
        exp = experimental_set(comps, model.azimuth, lag, int(exp_s.get("n_lags") or 10),
                               float(exp_s.get("angle_tol") or 22.5), exp_s.get("bandwidth"),
                               float(exp_s.get("vertical_tol") or max(med, 0.5)),
                               float(exp_s.get("downhole_lag") or med), float(exp_s.get("decluster_cell") or 0))
        exp["lag"] = lag
        figs["variography"] = P.variogram_png(exp, model, out_dir / "variography.png")
    if not blocks:
        return figs
    cols = aggregate_columns(blocks)
    for v in ("accumulation", "grade", "thickness", "classification"):
        if want(f"plan_{v}"):
            figs[f"plan_{v}"] = P.plan_png(cols, v, out_dir / f"plan_{v}.png", collars, rings,
                                           title=f"{P.PLAN_VALUES[v][0]} (block model flattened to 2D)")
    if want("block_model_3d"):
        figs["block_model_3d"] = P.block3d_png(blocks, out_dir / "block_model_3d.png",
                                               drillholes=P.drillholes_for_pits(repo, pits))
    if want("grade_tonnage"):
        figs["grade_tonnage"] = P.grade_tonnage_png(P.grade_tonnage(blocks), out_dir / "grade_tonnage.png")
    if want("swath") and comps.n:
        width = max(target.block_size_m * 2, 10.0)
        sw = {a: P.swath(blocks, comps, a, width if a != "depth" else est.block_height_m)
              for a in ("easting", "northing", "depth")}
        figs["swath"] = P.swath_png(sw, out_dir / "swath.png")
    az = (vario or {}).get("azimuth", 0.0)
    for name, a in (("section_long", az), ("section_cross", (az + 90) % 180)):
        if want(name):
            sec = S.auto_section(pits, a, max(target.block_size_m / 2, 5.0), name="L" if name == "section_long" else "X")
            if sec is not None:
                sd = S.build_section(repo, pits, sec, blocks, domain_radius=target.max_search_radius_m)
                figs[name] = S.section_png(sd, out_dir / f"{name}.png", "grade", False, S.auto_exaggeration(sd))
    return figs
