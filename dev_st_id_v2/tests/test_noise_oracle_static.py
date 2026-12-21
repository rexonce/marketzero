from noise_oracle import CELL_ID_AT_N0, CELL_ID_T_NSYM, NUMPY_VERSION_REQUIRED, stream_identifier


def test_cell_id_mappings_are_unique():
    assert len(set(CELL_ID_AT_N0.values())) == 4
    assert len(set(CELL_ID_T_NSYM.values())) == 8


def test_frozen_numpy_version_and_stream_identifier_format():
    assert NUMPY_VERSION_REQUIRED == "2.2.6"
    sid = stream_identifier(
        purpose="performance", family="AT", timing="target", cell=1, replicate=0,
        noise_channel="shared_audit_eta",
    )
    assert sid == "seed20261221/purpose1/family2/timing1/cell1/replicate0/channel2"
