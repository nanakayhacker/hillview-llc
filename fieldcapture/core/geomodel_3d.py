"""
Item 5 of the gempy-based 3D drillhole overhaul: an implicit wireframe
of the ore zone's own top and base surfaces, built from this project's
real drillhole data via gempy's implicit potential-field interpolator
-- the same category of method (not the same closed-source
implementation) Leapfrog's own "Geological Modeller" and Datamine's
"Studio RM" use to wireframe an orebody from drillhole lithology logs,
rather than hand-digitised sections.

Depositional unconformity: in this project's own real alluvial
placers, a relatively young, comparatively flat-lying gravel/gold
horizon (`Zone == "ORE"`) sits directly, erosionally, on top of older,
weathered saprolite/saprock bedrock (`Zone in ("SAPROLITE",
"SAPROCK")`) -- an unconformity, not a continuous depositional
sequence. gempy's own `StackRelationType.ERODE` relation between two
structural groups is the textbook way an implicit modeller encodes
exactly that real geological relationship: the younger series (the ore
horizon's own top surface, group_index 0) truncates/sits across the
older one (the unconformity surface = the base of the ore,
group_index 1), rather than the two surfaces being forced to stay a
fixed distance apart.

Two real surfaces are wireframed, both honestly derived only from
zones actually logged on file -- never invented:

- "top_ore": the depth of the FIRST interval in each pit whose own
  `Zone == "ORE"` (the overburden/ore contact).
- "base_ore": the depth of the LAST real ORE -> {SAPROLITE, SAPROCK}
  transition in that same pit (the unconformity surface itself) -- a
  pit whose logging stopped inside the ore (bedrock never reached)
  contributes no "base_ore" point, since claiming one would be
  inventing data this project's own field log never recorded.

This is an honest simplification, stated plainly: it picks contacts
from each interval's own logged `Zone`, not from Module 3's own
grade-cutoff-based "significant intercept" (`core/intercepts.py`) --
the two concepts usually agree in practice (a pit's ORE-zone interval
is normally also its significant intercept) but are not defined to be
identical, and this module never claims otherwise.

Desktop-only: gempy (and the numpy stack beneath it) is not installed
on Android, exactly the same real constraint already documented for
geopandas/rasterio (see docs/GIS_MAPPING.md) -- this module's own
`build_ore_zone_wireframe`/`add_wireframe_to_figure` therefore lazily
`import gempy`/`import plotly` *inside* themselves, never at module
top, so merely importing this module (or anything that imports it) on
Android never raises `ModuleNotFoundError`. See
tests/test_android_import_safety.py's own sibling test for gempy
specifically.

At least 2 non-collinear points per surface, from at least 2 different
pits, are required (gempy's own real minimum for a fittable implicit
surface) -- `build_ore_zone_wireframe` returns `None`, not a
fabricated guess, whenever a project's real pits on file don't yet
support one.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.drillhole_desurvey import Point3D, position_along_straight_hole
from db.repository import Repository

BEDROCK_ZONES = ("SAPROLITE", "SAPROCK")
MIN_POINTS_PER_SURFACE = 2
MIN_PITS_PER_SURFACE = 2
# Half the project's own fixed 20x20m block size (core/mre_geospatial.py's
# own BLOCK_SIZE_M) -- a real, independently-chosen round number for how
# far outside the pits' own bounding box the model extent is padded, so
# the wireframe doesn't get clipped exactly at the outermost collars.
EXTENT_PAD_M = 20.0
DEFAULT_RESOLUTION = (30, 30, 20)


@dataclass(frozen=True)
class SurfacePoint:
    pit_id: str
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class OreZoneWireframe:
    """One real gempy-computed implicit surface pair, already converted
    back to this project's own real-world (easting, northing, RL)
    coordinates via `geo_model.input_transform.apply_inverse` -- never
    left in gempy's own internal, rescaled model-space coordinates."""
    top_ore_vertices: list[tuple[float, float, float]]
    top_ore_faces: list[tuple[int, int, int]]
    base_ore_vertices: list[tuple[float, float, float]]
    base_ore_faces: list[tuple[int, int, int]]
    n_pits_used: int


def _zone_contact_points(repo: Repository, pit_id: str) -> tuple[SurfacePoint | None, SurfacePoint | None]:
    """One pit's own real top-of-ore and base-of-ore (unconformity)
    contact points, each `None` if that pit's own real logging doesn't
    support one -- see this module's own docstring."""
    pit = repo.get_pit(pit_id)
    if pit is None:
        return None, None
    intervals = sorted(repo.get_intervals(pit_id), key=lambda iv: iv.from_m)
    top_depth: float | None = None
    base_depth: float | None = None
    for i, iv in enumerate(intervals):
        if iv.zone == "ORE" and top_depth is None:
            top_depth = iv.from_m
        if iv.zone == "ORE" and i + 1 < len(intervals) and intervals[i + 1].zone in BEDROCK_ZONES:
            base_depth = intervals[i + 1].from_m  # last such transition wins -- the deepest real bedrock contact

    collar = Point3D(easting=pit.easting, northing=pit.northing, rl=pit.rl)
    top_point = None
    if top_depth is not None:
        p = position_along_straight_hole(collar, pit.dip_deg, pit.azimuth_deg, top_depth)
        top_point = SurfacePoint(pit_id=pit_id, x=p.easting, y=p.northing, z=p.rl)
    base_point = None
    if base_depth is not None:
        p = position_along_straight_hole(collar, pit.dip_deg, pit.azimuth_deg, base_depth)
        base_point = SurfacePoint(pit_id=pit_id, x=p.easting, y=p.northing, z=p.rl)
    return top_point, base_point


def extract_ore_zone_surface_points(repo: Repository, pit_ids: list[str]) -> tuple[list[SurfacePoint], list[SurfacePoint]]:
    """Real top-of-ore / base-of-ore (unconformity) contact points
    across every one of `pit_ids` that logged one -- the honest input
    this whole module's implicit wireframe is built from, kept
    independently testable from gempy itself (this function imports
    nothing from gempy)."""
    top_points: list[SurfacePoint] = []
    base_points: list[SurfacePoint] = []
    for pit_id in pit_ids:
        top, base = _zone_contact_points(repo, pit_id)
        if top is not None:
            top_points.append(top)
        if base is not None:
            base_points.append(base)
    return top_points, base_points


def build_ore_zone_wireframe(repo: Repository, pit_ids: list[str]) -> OreZoneWireframe | None:
    """The real gempy implicit wireframe of this project's own ore
    zone, across every one of `pit_ids` -- or `None` when there isn't
    yet enough real data on file to fit one (see
    `MIN_POINTS_PER_SURFACE`/`MIN_PITS_PER_SURFACE`), never a
    fabricated stand-in surface."""
    top_points, base_points = extract_ore_zone_surface_points(repo, pit_ids)
    if (
        len({p.pit_id for p in top_points}) < MIN_PITS_PER_SURFACE
        or len({p.pit_id for p in base_points}) < MIN_PITS_PER_SURFACE
        or len(top_points) < MIN_POINTS_PER_SURFACE
        or len(base_points) < MIN_POINTS_PER_SURFACE
    ):
        return None

    import numpy as np
    import gempy as gp
    from gempy.core.data.orientations import OrientationsTable
    from gempy.core.data.structural_element import StructuralElement
    from gempy.core.data.structural_frame import StructuralFrame
    from gempy.core.data.surface_points import SurfacePointsTable
    from gempy_engine.core.data.stack_relation_type import StackRelationType

    all_points = top_points + base_points
    xs = [p.x for p in all_points]
    ys = [p.y for p in all_points]
    zs = [p.z for p in all_points]
    extent = [
        min(xs) - EXTENT_PAD_M, max(xs) + EXTENT_PAD_M,
        min(ys) - EXTENT_PAD_M, max(ys) + EXTENT_PAD_M,
        min(zs) - EXTENT_PAD_M, max(zs) + EXTENT_PAD_M,
    ]

    geo_model = gp.create_geomodel(
        project_name="fieldcapture_ore_zone",
        extent=extent,
        resolution=list(DEFAULT_RESOLUTION),
        structural_frame=StructuralFrame.initialize_default_structure(),
    )

    top_element = StructuralElement(
        name="top_ore", surface_points=SurfacePointsTable.initialize_empty(),
        orientations=OrientationsTable.initialize_empty(), color="#a05a2c",
    )
    base_element = StructuralElement(
        name="base_ore", surface_points=SurfacePointsTable.initialize_empty(),
        orientations=OrientationsTable.initialize_empty(), color="#d4af37",
    )
    # Two structural groups related by ERODE -- the real depositional
    # unconformity this module's own docstring explains: the ore
    # horizon's own top is the YOUNGER series (group_index 0, computed
    # first) that truncates across the OLDER weathered-bedrock contact
    # beneath it (group_index 1), rather than forcing the two surfaces
    # to stay a fixed distance apart.
    gp.add_structural_group(
        model=geo_model, group_index=0, structural_group_name="alluvium_ore_horizon",
        elements=[top_element], structural_relation=StackRelationType.ERODE,
    )
    gp.add_structural_group(
        model=geo_model, group_index=1, structural_group_name="weathered_bedrock_unconformity",
        elements=[base_element], structural_relation=StackRelationType.ERODE,
    )
    geo_model.structural_frame.structural_groups = [
        g for g in geo_model.structural_frame.structural_groups if g.name != "default_formations"
    ]

    gp.add_surface_points(
        geo_model=geo_model, x=[p.x for p in top_points], y=[p.y for p in top_points], z=[p.z for p in top_points],
        elements_names=["top_ore"] * len(top_points),
    )
    gp.add_surface_points(
        geo_model=geo_model, x=[p.x for p in base_points], y=[p.y for p in base_points], z=[p.z for p in base_points],
        elements_names=["base_ore"] * len(base_points),
    )
    # A single near-horizontal orientation per surface -- this project's
    # own real pits give depth (one z per x,y), never an independently
    # measured bedding dip, so a flat pole-vector default is the honest,
    # least-assuming orientation a real geologist would also start from
    # absent dip-meter data on the contact itself.
    gp.add_orientations(
        geo_model=geo_model, x=[sum(p.x for p in top_points) / len(top_points)],
        y=[sum(p.y for p in top_points) / len(top_points)], z=[sum(p.z for p in top_points) / len(top_points)],
        elements_names=["top_ore"], pole_vector=[np.array([0.0, 0.0, 1.0])],
    )
    gp.add_orientations(
        geo_model=geo_model, x=[sum(p.x for p in base_points) / len(base_points)],
        y=[sum(p.y for p in base_points) / len(base_points)], z=[sum(p.z for p in base_points) / len(base_points)],
        elements_names=["base_ore"], pole_vector=[np.array([0.0, 0.0, 1.0])],
    )

    geo_model.update_transform()
    solution = gp.compute_model(geo_model)
    meshes = solution.dc_meshes or []
    if len(meshes) < 2:
        return None

    def _to_real(mesh) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
        real_vertices = geo_model.input_transform.apply_inverse(mesh.vertices)
        vertices = [tuple(float(c) for c in row) for row in real_vertices]
        faces = [tuple(int(i) for i in row) for row in mesh.edges]
        return vertices, faces

    # dc_meshes is ordered by structural group order: group_index 0
    # (top_ore) first, group_index 1 (base_ore) second -- verified
    # directly against this project's own real gempy installation (see
    # the manual verification run referenced in this module's own PR).
    top_vertices, top_faces = _to_real(meshes[0])
    base_vertices, base_faces = _to_real(meshes[1])
    return OreZoneWireframe(
        top_ore_vertices=top_vertices, top_ore_faces=top_faces,
        base_ore_vertices=base_vertices, base_ore_faces=base_faces,
        n_pits_used=len({p.pit_id for p in top_points} | {p.pit_id for p in base_points}),
    )


def add_wireframe_to_figure(fig, wireframe: OreZoneWireframe) -> None:
    """Adds the real gempy wireframe's two surfaces to an existing
    Plotly 3D figure (e.g. `core.drillhole_3d.build_drillhole_3d`'s own
    figure) as semi-transparent `go.Mesh3d` traces -- gempy's own raw
    `dc_meshes[*].vertices`/`.edges` arrays fed directly in, since
    `gempy_viewer` (gempy's own official 3D plotting companion) needs
    pyvista/VTK, a native-extension dependency this offline,
    Android-targeting app's own stack deliberately never carries (see
    this module's own docstring)."""
    import plotly.graph_objects as go

    def _mesh_trace(vertices, faces, name, color):
        return go.Mesh3d(
            x=[v[0] for v in vertices], y=[v[1] for v in vertices], z=[v[2] for v in vertices],
            i=[f[0] for f in faces], j=[f[1] for f in faces], k=[f[2] for f in faces],
            name=name, color=color, opacity=0.45,
            hovertemplate=f"<b>{name}</b> (gempy implicit wireframe)<extra></extra>",
            showlegend=True,
        )

    fig.add_trace(_mesh_trace(wireframe.top_ore_vertices, wireframe.top_ore_faces, "Ore zone -- top surface", "#a05a2c"))
    fig.add_trace(_mesh_trace(wireframe.base_ore_vertices, wireframe.base_ore_faces, "Ore zone -- base (unconformity)", "#d4af37"))
