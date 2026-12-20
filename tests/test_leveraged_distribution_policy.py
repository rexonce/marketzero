import json
from scripts.leveraged_distribution_policy import distribution_net70_bp, expected_edge_bp


def test_amount_beats_forecast_for_net_distribution():
    amount, source = distribution_net70_bp(
        {"dividend_rate_usd": 0.5},
        {"net_70pct_forecast_yield_bp": 20.0},
        10.0,
    )
    assert amount == 350.0
    assert source == "point_in_time_amount"


def test_forecast_fallback_and_no_evidence():
    assert distribution_net70_bp(None, {"net_70pct_forecast_yield_bp": 20.0}, 10.0) == (15.0, "trailing_forecast_confidence_x0.75")
    assert distribution_net70_bp(None, {"net_70pct_forecast_yield_bp": 20.0, "freeze_type": "leveraged_distribution_ensemble_forecast", "confidence": "medium_low"}, 10.0) == (20.0, "ensemble_forecast_confidence_x1")
    assert distribution_net70_bp(None, None, 10.0) == (0.0, "no_amount_evidence")


def test_edge_charges_negative_basis_and_negative_funding_only_conservatively():
    out = expected_edge_bp(100.0, 2.0, -20.0, -0.0001)
    assert out["basis_discount_cost_bp"] == 20.0
    assert out["funding_cost_bp"] == 3.0
    assert out["expected_net_edge_bp"] == 37.0


def test_positive_funding_reduces_cost_but_positive_basis_is_not_credited():
    out = expected_edge_bp(100.0, 2.0, 20.0, 0.0001)
    assert out["basis_discount_cost_bp"] == 0.0
    assert out["funding_cost_bp"] == -3.0
    assert out["expected_net_edge_bp"] == 63.0


def test_freeze_decisions_ranks_top_three_positive_candidates(monkeypatch):
    import scripts.freeze_leveraged_distribution_decisions as mod

    freezes = []
    for symbol in ["AAA", "BBB", "CCC", "DDD", "EEE"]:
        freezes.append({
            "freeze_type": "leveraged_distribution_announcement_reaction_shadow",
            "event_key": f"{symbol}|2026-12-23",
            "symbol": symbol,
            "ex_date": "2026-12-23",
            "reference_time_utc": "2026-12-23T01:00:00+00:00",
        })

    edges = {"AAA": 50.0, "BBB": 40.0, "CCC": 30.0, "DDD": 20.0, "EEE": -5.0}

    def fake_candidate(freeze, calendar_rows, forecast_rows, futures_dir, spot_dir, decision_ms, *extra):
        return {
            "event_key": freeze["event_key"], "symbol": freeze["symbol"], "ex_date": freeze["ex_date"],
            "decision_time_utc": mod.iso_ms(decision_ms), "status": "evaluated",
            "expected_net_edge_bp": edges[freeze["symbol"]],
        }

    monkeypatch.setattr(mod, "candidate_row", fake_candidate)
    out = mod.freeze_decisions(freezes, [], [], __import__('pathlib').Path('.'), __import__('pathlib').Path('.'), "2026-12-23", now_ms=1_800_000_000_000)
    entered = {row["symbol"] for row in out if row["decision"] == "enter"}
    assert entered == {"AAA", "BBB", "CCC"}
    assert [row for row in out if row["symbol"] == "DDD"][0]["decision_reason"] == "positive_edge_but_ranked_below_max_positions"
    assert [row for row in out if row["symbol"] == "EEE"][0]["decision_reason"] == "nonpositive_expected_net_edge"


def test_freeze_decisions_does_not_backdate_entry_before_shadow_freeze(monkeypatch):
    import scripts.freeze_leveraged_distribution_decisions as mod

    freeze = {
        "freeze_type": "leveraged_distribution_announcement_reaction_shadow",
        "freeze_utc": "2026-12-23T00:30:00+00:00",
        "event_key": "AAA|2026-12-23",
        "symbol": "AAA",
        "ex_date": "2026-12-23",
        "reference_time_utc": "2026-12-23T01:00:00+00:00",
    }
    monkeypatch.setattr(mod, "candidate_row", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("backdated candidate evaluated")))
    out = mod.freeze_decisions([freeze], [], [], __import__('pathlib').Path('.'), __import__('pathlib').Path('.'), "2026-12-23", now_ms=1_800_000_000_000)
    assert out == []


def test_freeze_decision_main_skips_already_frozen_due_events(tmp_path, monkeypatch, capsys):
    import sys
    import scripts.freeze_leveraged_distribution_decisions as mod

    shadow = tmp_path / "shadow.jsonl"
    calendar = tmp_path / "calendar.jsonl"
    forecast = tmp_path / "forecast.jsonl"
    out = tmp_path / "decisions.jsonl"
    shadow.write_text(json.dumps({
        "freeze_type": "leveraged_distribution_announcement_reaction_shadow",
        "event_key": "AAA|2026-12-23",
        "symbol": "AAA",
        "ex_date": "2026-12-23",
        "reference_time_utc": "2026-12-23T01:00:00+00:00",
    }) + "\n")
    calendar.write_text("")
    forecast.write_text("")
    out.write_text(json.dumps({
        "freeze_type": "leveraged_distribution_policy_decision",
        "event_key": "AAA|2026-12-23",
        "decision_time_utc": "2026-12-22T22:00:00+00:00",
    }) + "\n")
    monkeypatch.setattr(mod, "freeze_decisions", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not re-evaluate")))
    monkeypatch.setattr(sys, "argv", [
        "freeze", "--shadow-freeze-path", str(shadow), "--calendar-paths", str(calendar),
        "--forecast-path", str(forecast), "--futures-dir", str(tmp_path), "--spot-dir", str(tmp_path),
        "--ex-date", "2026-12-23", "--out", str(out), "--asof-utc", "2026-12-22T22:00:01+00:00",
    ])
    assert mod.main() == 0
    assert "skipped_existing_decisions" in capsys.readouterr().out


def test_structural_only_very_low_confidence_forecast_is_halved():
    value, source = distribution_net70_bp(
        None,
        {"freeze_type": "leveraged_distribution_ensemble_forecast", "net_70pct_forecast_yield_bp": 100.0, "confidence": "very_low"},
        10.0,
    )
    assert value == 50.0
    assert "confidence_x0.5" in source


def test_decision_time_uses_ex_midnight_only_for_same_day_events():
    import scripts.freeze_leveraged_distribution_decisions as mod

    same_day = {"ex_date": "2026-12-23", "reference_time_utc": "2026-12-23T01:00:00+00:00"}
    delayed = {"ex_date": "2026-12-10", "reference_time_utc": "2026-12-17T01:00:00+00:00"}
    assert mod.iso_ms(mod.decision_time_ms(same_day)) == "2026-12-22T22:00:00+00:00"
    assert mod.iso_ms(mod.decision_time_ms(delayed)) == "2026-12-16T23:00:00+00:00"


def test_freeze_decisions_deduplicates_same_symbol_decision_clock(monkeypatch):
    import scripts.freeze_leveraged_distribution_decisions as mod
    decision_ms=1_800_000_000_000
    def freeze(suffix,freeze_utc,reference):
        return {"freeze_type":"leveraged_distribution_announcement_reaction_shadow","event_key":"MUU|2026-12-17|"+suffix,"symbol":"MUU","ex_date":"2026-12-17","reference_time_utc":reference,"freeze_utc":freeze_utc}
    rows=[]
    monkeypatch.setattr(mod,"candidate_row",lambda freeze,*args,**kwargs: rows.append(freeze["event_key"]) or {"event_key":freeze["event_key"],"decision_time_utc":"x","status":"missing"})
    out=mod.freeze_decisions([
        freeze("old","2026-12-16T06:45:00+00:00","2026-12-17T01:30:00+00:00"),
        freeze("new","2026-12-16T06:50:00+00:00","2026-12-17T01:00:00+00:00"),
    ],[],[],__import__('pathlib').Path('.'),__import__('pathlib').Path('.'),"2026-12-17",now_ms=1_797_500_000_000)
    assert rows==["MUU|2026-12-17|new"]
    assert len(out)==1


def test_freeze_decisions_excludes_delayed_activation_after_record_date(monkeypatch):
    import scripts.freeze_leveraged_distribution_decisions as mod
    freeze={
        "freeze_type":"leveraged_distribution_announcement_reaction_shadow",
        "event_key":"MUU|2026-12-17|delayed","symbol":"MUU","ex_date":"2026-12-17",
        "reference_time_utc":"2026-12-17T01:00:00+00:00","freeze_utc":"2026-12-16T06:50:00+00:00",
        "calendar_event_latest_at_freeze":{"ex_date":"2026-12-10"},
    }
    monkeypatch.setattr(mod,"candidate_row",lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError("must not evaluate as carry")))
    out=mod.freeze_decisions([freeze],[],[],__import__('pathlib').Path('.'),__import__('pathlib').Path('.'),"2026-12-17",now_ms=1_797_500_000_000)
    assert out[0]["decision"]=="cash"
    assert out[0]["status"]=="activation_after_record_date_not_carry_eligible"
    assert out[0]["underlying_calendar_ex_date"]=="2026-12-10"


def test_freeze_decisions_excludes_multiplier_activation_after_exit(monkeypatch):
    import scripts.freeze_leveraged_distribution_decisions as mod
    freeze={
        "freeze_type":"leveraged_distribution_announcement_reaction_shadow",
        "event_key":"ABC|2026-12-17","symbol":"ABC","ex_date":"2026-12-17",
        "reference_time_utc":"2026-12-17T00:00:00+00:00","freeze_utc":"2026-12-16T06:50:00+00:00",
        "calendar_event_latest_at_freeze":{"ex_date":"2026-12-17","multiplier_adjustment_time_utc":"2026-12-24T01:00:00+00:00"},
    }
    monkeypatch.setattr(mod,"candidate_row",lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError("must not evaluate as carry")))
    out=mod.freeze_decisions([freeze],[],[],__import__('pathlib').Path('.'),__import__('pathlib').Path('.'),"2026-12-17",now_ms=1_797_500_000_000)
    assert out[0]["decision"]=="cash"
    assert out[0]["status"]=="multiplier_activation_after_policy_exit"


def test_freeze_decisions_uses_post_freeze_adjustment_notice(monkeypatch):
    import scripts.freeze_leveraged_distribution_decisions as mod
    freeze={
        "freeze_type":"leveraged_distribution_announcement_reaction_shadow",
        "event_key":"ABC|2026-12-17","symbol":"ABC","ex_date":"2026-12-17",
        "reference_time_utc":"2026-12-17T00:00:00+00:00","freeze_utc":"2026-12-16T06:50:00+00:00",
        "calendar_event_latest_at_freeze":{"ex_date":"2026-12-17"},
    }
    calendar=[{"symbol":"ABC","ex_date":"2026-12-17","captured_utc":"2026-12-16T10:00:00+00:00","multiplier_adjustment_time_utc":"2026-12-24T01:00:00+00:00"}]
    monkeypatch.setattr(mod,"candidate_row",lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError("must not evaluate as carry")))
    out=mod.freeze_decisions([freeze],calendar,[],__import__('pathlib').Path('.'),__import__('pathlib').Path('.'),"2026-12-17",now_ms=1_797_500_000_000)
    assert out[0]["status"]=="multiplier_activation_after_policy_exit"
    assert out[0]["multiplier_adjustment_evidence"]=="point_in_time_calendar"
