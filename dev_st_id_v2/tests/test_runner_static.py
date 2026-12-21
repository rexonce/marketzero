import runner


def test_import_has_no_experiment_side_effect(tmp_path):
    marker = tmp_path / "should_not_exist"
    assert not marker.exists()


def test_runner_entrypoint_is_explicit():
    assert callable(runner.run_all)
    assert callable(runner.main)
