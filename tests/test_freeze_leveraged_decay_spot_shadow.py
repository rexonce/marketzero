from scripts.freeze_leveraged_decay_spot_shadow import build_opening, perp_levels, spot_levels


def test_spot_and_perp_level_parsers_accept_native_schemas():
    assert spot_levels({"bids": [["1", "2"]], "asks": [["2", "3"]]})["asks"] == [[2.0, 3.0]]
    assert perp_levels({"data": {"b": [["1", "2"]], "a": [["2", "3"]]}})["bids"] == [[1.0, 2.0]]


def test_opening_freeze_sizes_spot_to_leverage_times_short():
    perp = {"data": {"b": [["10", "100"]], "a": [["10.1", "100"]]}}
    spot = {"bids": [["99", "10"]], "asks": [["100", "10"]]}
    row = build_opening("MUU", 2.0, perp, spot)
    assert row["status"] == "frozen"
    assert row["leveraged_short_quantity"] == -25.0
    assert row["underlying_spot_quantity"] == 5.0
    assert row["underlying_entry_fee_usd"] == 0.5
