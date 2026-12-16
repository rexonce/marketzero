from scripts.bstock_supply_breakdown_recorder import uint256_hex_quantity


def test_uint256_hex_quantity():
    assert uint256_hex_quantity(hex(10**18)) == 1.0
    assert uint256_hex_quantity(None) is None
