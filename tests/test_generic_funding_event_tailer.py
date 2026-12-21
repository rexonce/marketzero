from scripts.generic_funding_event_tailer import process_mark_observation


def obs(ms, next_funding_ms, rate=0.0, price=100.0):
    return {"ms": ms, "symbol": "TESTUSDT", "next_funding_ms": next_funding_ms, "rate": rate, "price": price}


def test_process_mark_observation_emits_active_hourly_boundary_after_time_reaches_it():
    state = {}
    assert process_mark_observation(state, obs(999, 1000, rate=0.001)) == []
    emitted = process_mark_observation(state, obs(1000, 2000))
    assert emitted == [{"boundary_ms": 1000, "ms": 999, "price": 100.0, "rate": 0.001}]


def test_process_mark_observation_does_not_emit_cancelled_interim_boundary():
    state = {}
    process_mark_observation(state, obs(100, 200, rate=0.001))
    process_mark_observation(state, obs(101, 800))
    assert process_mark_observation(state, obs(201, 800)) == []


def test_process_mark_observation_emits_when_boundary_is_active_again_before_crossing():
    state = {}
    process_mark_observation(state, obs(100, 200, rate=0.001))
    process_mark_observation(state, obs(101, 800))
    process_mark_observation(state, obs(198, 800))
    process_mark_observation(state, obs(199, 200, rate=0.002, price=101.0))
    emitted = process_mark_observation(state, obs(201, 800))
    assert emitted == [{"boundary_ms": 200, "ms": 199, "price": 101.0, "rate": 0.002}]
