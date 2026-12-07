"""Interactive 2D plan and 3D terrain viewer for the GIS & Geology page (core/gis_scene.py builds the data).

geopandas/scipy are imported inside the views so webapp.app still imports on Android."""
from __future__ import annotations

from flask import jsonify, render_template, request

from core.gis import GisError


def register(app, repo, current_project, import_error_message):
    @app.route("/gis/viewer")
    def gis_viewer():
        project = current_project()
        return render_template(
            "gis_viewer.html",
            projects=[r["name"] for r in repo.list_projects()],
            project=project,
            epsg_code=repo.get_project_epsg_code(project) if project else None,
            n_layers=len(repo.list_gis_layers(project)) if project else 0,
        )

    @app.route("/gis/scene.json")
    def gis_scene_json():
        project = current_project()
        if not project:
            return jsonify(error="No project yet."), 400
        try:
            from core.gis_scene import build_scene
        except ImportError as e:
            return jsonify(error=import_error_message("The GIS viewer", e)), 503
        try:
            return jsonify(build_scene(repo, project, app.layers_dir))
        except GisError as e:
            return jsonify(error=str(e)), 400
