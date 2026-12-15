from scripts.download_xyz_specifications import parse_specification_table


def test_parse_specification_table_extracts_official_fields():
    page = """
    <table><tr><th>#</th><th>Instrument</th><th>Description</th><th>Underlying</th><th>Max Leverage</th><th>Discovery Bound</th><th>Discovery Bound Resets</th><th>Margin Mode</th><th>External Session Hours</th><th>Internal Session Hours</th><th>Funding Rate Multiplier</th><th>Mark Clamp</th></tr>
    <tr><td>16</td><td>NVDA</td><td>NVIDIA</td><td>NVDA / USD</td><td>10x</td><td>±10%</td><td>1</td><td>Cross Margin</td><td>24/5</td><td>weekend</td><td>0.5</td><td>1%</td></tr></table>
    """
    rows = parse_specification_table(page)
    assert rows == [{
        "instrument": "NVDA", "description": "NVIDIA", "underlying": "NVDA / USD",
        "max_leverage": "10x", "discovery_bound": "±10%", "discovery_bound_resets": "1",
        "margin_mode": "Cross Margin", "external_session_hours": "24/5", "internal_session_hours": "weekend",
        "funding_rate_multiplier": "0.5", "mark_clamp": "1%",
    }]


def test_parse_specification_table_rejects_changed_schema():
    try:
        parse_specification_table("<table><tr><th>Instrument</th></tr><tr><td>NVDA</td></tr></table>")
    except ValueError as exc:
        assert "unexpected specification table header" in str(exc)
    else:
        raise AssertionError("schema change should fail closed")


def test_block_breaks_separate_adjacent_sessions():
    page = """
    <table><tr><th>#</th><th>Instrument</th><th>Description</th><th>Underlying</th><th>Max Leverage</th><th>Discovery Bound</th><th>Discovery Bound Resets</th><th>Margin Mode</th><th>External Session Hours</th><th>Internal Session Hours</th><th>Funding Rate Multiplier</th><th>Mark Clamp</th></tr>
    <tr><td>1</td><td>KIOXIA</td><td>x</td><td>y</td><td>10x</td><td>10%</td><td>2</td><td>Normal Isolated</td><td><p>Morning Session: 8:20 AM JST</p><p>Afternoon Session: 5:00 PM JST</p></td><td>closed</td><td>0.5</td><td>1%</td></tr></table>
    """
    row = parse_specification_table(page)[0]
    assert row["external_session_hours"] == "Morning Session: 8:20 AM JST Afternoon Session: 5:00 PM JST"
    assert "JSTAfternoon" not in row["external_session_hours"]
