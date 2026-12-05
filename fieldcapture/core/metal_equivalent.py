"""
Feature 1 -- metal-equivalent grade, pure arithmetic, no I/O.

Lets an MRE block or intercept that carries more than one logged analyte
(Au plus, e.g., Ag or a base metal) report one combined "Au-equivalent"
number, the standard resource-reporting convention for a poly-metallic
deposit: each secondary analyte's own grade is converted to the gold
grade that would be worth the same, via a price ratio (that analyte's
price relative to gold's) and a recovery ratio (that analyte's own plant/
wash recovery relative to gold's), then summed onto Au's own grade.

Per `core/project_metal_equivalent_config`'s own schema, these two ratios
are a PROJECT-level configuration the geologist enters once (not
hardcoded commodity prices this app would otherwise have to keep
updated, and never silently assumed) -- so `compute_au_eq_grade` takes
them as plain data, never looks them up itself.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MetalEquivalentFactor:
    analyte: str
    price_ratio_to_au: float      # that analyte's price / Au's price
    recovery_ratio_to_au: float   # that analyte's own recovery / Au's own recovery


def compute_au_eq_grade(
    au_grade_g_m3: float | None,
    secondary_grades_g_m3: dict[str, float],
    factors: list[MetalEquivalentFactor],
) -> float | None:
    """`None` when there is nothing to compute from (no Au grade yet,
    or no factors configured for this project at all) -- never a
    fabricated number standing in for "not configured." Otherwise:
    Au's own grade, plus each secondary analyte's own logged grade
    converted onto Au's scale, for every analyte that has BOTH a
    logged grade AND a configured factor (an analyte with one but not
    the other contributes nothing, rather than guessing the missing
    half)."""
    if au_grade_g_m3 is None or not factors:
        return None

    total = au_grade_g_m3
    factors_by_analyte = {f.analyte: f for f in factors}
    for analyte, grade in secondary_grades_g_m3.items():
        factor = factors_by_analyte.get(analyte)
        if factor is None or grade is None:
            continue
        total += grade * factor.price_ratio_to_au * factor.recovery_ratio_to_au
    return total
