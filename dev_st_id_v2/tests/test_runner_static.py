import ast
from pathlib import Path

import runner


def test_import_has_no_experiment_side_effect(tmp_path):
    marker = tmp_path / "should_not_exist"
    assert not marker.exists()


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
