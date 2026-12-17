from scripts.paired_leveraged_decay_shadow import build_pair_opening


def test_pair_opening_shorts_both_legs_equal_notional():
    row = {"data": {"b": [["10", "100"]], "a": [["10.1", "100"]]}}
    opening = build_pair_opening("X", {"bull": "BUSDT", "bear": "SUSDT", "leverage": 3.0}, row, row)
    assert opening["status"] == "frozen"
    assert opening["legs"]["bull"]["short_quantity"] == -25.0
    assert opening["legs"]["bear"]["short_quantity"] == -25.0
