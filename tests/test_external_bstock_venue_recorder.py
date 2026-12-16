from scripts.external_bstock_venue_recorder import parse_levels


def test_parse_levels_numeric():
    assert parse_levels([["14.02", "3.5"]]) == [[14.02, 3.5]]
