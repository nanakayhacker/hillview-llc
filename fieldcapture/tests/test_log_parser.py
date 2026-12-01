"""
core/log_parser.py, verified against the user's own two real raw field
logs, verbatim (including their actual whitespace irregularities --
"0.0 m -0.8 m" vs "0.0 m- 2.2 m" vs "0.8m - 1.0m", and the real quirk
that a blank line separates each interval block from the next one but
NOT the header from the first interval block).
"""
import pytest

from core.log_parser import LogParseError, parse_raw_pit_log

PRN134_RAW = """PRN134
230555E, 699215N, RL = 87
0.0 m -0.8 m
Overburden
0.1m³
Traces of Au particles

0.8m - 1.0m
Brownish sandy gravel with sub-rounded cobbles and pebbles
0.80m³
Relics of Au particles

1.0m - 1.2m
Greenish grey clayey saprolite
0.70m³
Specks of fine gold Au particles """

PRN116_RAW = """PRN116
230462E, 699472N
0.0 m- 2.2 m
Overburden
0.30m³
Traces of fine gold

2.2 m - 2.5m
Dark loamy Grey sandy clayey gravel with organic matter content
0.70m³
Visible specks of coarse grained gold particles

2.5m - 2.7m
Yellowish sandy clayey gravel with sub-rounded pebbles and cobbles + Relics of Quartz frags
1.00m³
Traces of Insignificant mass of gold

2.7m - 3.1m
Yellowish brown sandy clayey gravel with sub-rounded pebbles and cobbles
1.00m³
Relics of fine grained Au particles


3.1m - 3.4m
Yellowish Grey clayey gravel with relics of sub-angular quartz frags + sub-rounded pebbles
0.70m³
Relics of coarse grained Au particles


3.4m - 3.6m
Yellowish Clayey Saprolite
0.50m³
Traces of Insignificant mass of gold
"""


def test_prn134_header():
    result = parse_raw_pit_log(PRN134_RAW)
    assert result.pit_id == "PRN134"
    assert result.easting == 230555.0
    assert result.northing == 699215.0
    assert result.rl == 87.0
    assert result.warnings == []


def test_prn134_intervals_from_to_and_volume():
    result = parse_raw_pit_log(PRN134_RAW)
    assert len(result.intervals) == 3
    assert [(iv.from_m, iv.to_m) for iv in result.intervals] == [(0.0, 0.8), (0.8, 1.0), (1.0, 1.2)]
    assert [iv.box_volume_m3 for iv in result.intervals] == [0.1, 0.8, 0.7]
    # headpan_count is box_volume_m3 inverted through core/computations.py's
    # own formula (box_volume_m3 = headpan_count * 0.1 / 8)
    assert [iv.headpan_count for iv in result.intervals] == [8, 64, 56]


def test_prn134_first_interval_overburden_is_not_dropped():
    """Regression check for the real bug this parser's own first draft
    had: with no blank line between the header and the first interval
    block, a naive blank-line/paragraph split silently swallowed the
    Overburden interval whole."""
    result = parse_raw_pit_log(PRN134_RAW)
    first = result.intervals[0]
    assert first.description == "Overburden"
    assert first.lithology == "TOPSOIL"
    assert first.zone == "OVERBURDEN"
    assert first.color is None
    assert "Could not infer a color" in first.warnings[0]


def test_prn134_lithology_color_zone_inference():
    result = parse_raw_pit_log(PRN134_RAW)
    gravel, saprolite = result.intervals[1], result.intervals[2]
    assert (gravel.lithology, gravel.color, gravel.zone) == ("GRAVEL", "BR", "ORE")
    assert (saprolite.lithology, saprolite.color, saprolite.zone) == ("SAPROLITE", "GY", "SAPROLITE")


def test_prn134_recovery_remarks_canonicalised():
    result = parse_raw_pit_log(PRN134_RAW)
    overburden, gravel, saprolite = result.intervals
    assert overburden.recovery_remarks_raw == "Traces of Au particles"
    assert overburden.recovery_remarks_canonical_id is not None
    assert "Relics" in gravel.recovery_remarks_canonical_id
    assert "Visible" in saprolite.recovery_remarks_canonical_id


def test_prn134_au_weight_is_never_set_by_the_parser():
    """A raw field log is written before lab results exist -- there is
    no au_weight_g anywhere in this module's output; ParsedInterval has
    no such field at all, so there is nothing to accidentally set."""
    result = parse_raw_pit_log(PRN134_RAW)
    assert not hasattr(result.intervals[0], "au_weight_g")


def test_prn116_header_has_no_rl_and_warns():
    result = parse_raw_pit_log(PRN116_RAW)
    assert result.pit_id == "PRN116"
    assert result.easting == 230462.0
    assert result.northing == 699472.0
    assert result.rl is None
    assert any("No RL given" in w for w in result.warnings)


def test_prn116_all_six_intervals_parsed_in_order():
    result = parse_raw_pit_log(PRN116_RAW)
    assert len(result.intervals) == 6
    assert [(iv.from_m, iv.to_m) for iv in result.intervals] == [
        (0.0, 2.2), (2.2, 2.5), (2.5, 2.7), (2.7, 3.1), (3.1, 3.4), (3.4, 3.6),
    ]
    assert [iv.headpan_count for iv in result.intervals] == [24, 56, 80, 80, 56, 40]


def test_prn116_lithology_and_zone_for_every_interval():
    result = parse_raw_pit_log(PRN116_RAW)
    expected = ["TOPSOIL", "GRAVEL", "GRAVEL", "GRAVEL", "GRAVEL", "SAPROLITE"]
    assert [iv.lithology for iv in result.intervals] == expected
    expected_zones = ["OVERBURDEN", "ORE", "ORE", "ORE", "ORE", "SAPROLITE"]
    assert [iv.zone for iv in result.intervals] == expected_zones


def test_parse_raises_on_missing_coordinates():
    with pytest.raises(LogParseError, match="Easting/Northing"):
        parse_raw_pit_log("PRN999\nNo coordinates here\n0.0m - 1.0m\nGravel\n1.0m³\nTraces")


def test_parse_raises_on_empty_input():
    with pytest.raises(LogParseError):
        parse_raw_pit_log("   ")


def test_parse_warns_but_does_not_crash_on_an_unrecognised_lithology_description():
    text = "PRN900\n100E, 200N\n0.0m - 1.0m\nMysterious purple glowing rock\n1.0m³\nTraces of Au"
    result = parse_raw_pit_log(text)
    assert len(result.intervals) == 1
    assert result.intervals[0].lithology is None
    assert result.intervals[0].zone is None
    assert any("Could not infer a lithology" in w for w in result.intervals[0].warnings)
