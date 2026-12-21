import ast
from pathlib import Path

import runner


def test_runner_entrypoint_is_explicit():
    assert callable(runner.run_all)
    assert callable(runner.main)


def test_run_all_is_not_called_at_module_top_level():
    tree = ast.parse(Path(runner.__file__).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for subnode in ast.walk(node):
            if isinstance(subnode, ast.Call) and isinstance(subnode.func, ast.Name) and subnode.func.id == "run_all":
                raise AssertionError("run_all is called at module top level")


def test_main_maps_terminal_statuses_to_frozen_exit_codes(monkeypatch):
    statuses = [
        ("COMPLETED", 0),
        ("INCONCLUSIVE-HARNESS", 2),
        ("PROTOCOL-INVALID", 2),
        ("LEAKAGE-INVALID", 2),
        ("CALIBRATION-FAIL", 2),
        ("CALIBRATION-UNCERTAIN", 2),
    ]
    remaining = list(statuses)

    def fake_run_all(*args, **kwargs):
        status, _ = remaining.pop(0)
        return {"status": status}

    monkeypatch.setattr(runner, "run_all", fake_run_all)
    observed = [runner.main(["--protocol", "unused", "--output", "unused"]) for _ in statuses]
    assert observed == [code for _, code in statuses]
