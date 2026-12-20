from scripts.bstock_multiplier_recorder import parse_pending, scaled_multiplier


def word(value: int) -> str:
    return f"{value:064x}"


def test_scaled_multiplier_decodes_18_decimal_fixed_point():
    assert scaled_multiplier("0x" + word(int(1.0039519680686277 * 1e18))) == 1.0039519680686277


def test_parse_pending_empty():
    assert parse_pending("0x" + word(0) + word(0)) == (None, None)


def test_parse_pending_multiplier_and_effective_timestamp():
    multiplier, effective = parse_pending("0x" + word(int(1.01 * 1e18)) + word(1_800_000_000))
    assert multiplier == 1.01
    assert effective == 1_800_000_000


def test_total_supply_uses_same_18_decimal_scaling():
    assert scaled_multiplier("0x" + word(123_450_000_000_000_000_000)) == 123.45
