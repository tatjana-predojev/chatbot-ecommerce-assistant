from pathlib import Path

import pytest

from pipeline import build


def make_outputs(step: build.Step, data_dir: Path, results_dir: Path) -> None:
    for output in step.outputs:
        path = data_dir / output
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    if step.script == "catalogue.py":
        results_dir.mkdir(exist_ok=True)
        (results_dir / "data.md").touch()


def test_runs_all_steps_once_and_in_order(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ran = []

    def run(step: build.Step, data_dir: Path, results_dir: Path) -> None:
        ran.append(step.script)
        make_outputs(step, data_dir, results_dir)

    build.build(tmp_path / "data", tmp_path / "results", run)
    assert ran == ["esci.py", "metadata.py", "segments.py", "reviews.py", "catalogue.py"]
    assert "to download: 46.8 GB" in capsys.readouterr().out
    build.build(tmp_path / "data", tmp_path / "results", run)
    assert len(ran) == 5
    assert "to download: 0.0 GB" in capsys.readouterr().out


def test_a_partly_finished_step_runs_again(tmp_path: Path) -> None:
    data, results = tmp_path / "data", tmp_path / "results"
    for step in build.STEPS:
        make_outputs(step, data, results)
    assert build.missing_steps(data, results) == []
    (data / "products" / "review_stats.parquet").unlink()
    (results / "data.md").unlink()
    assert [step.script for step in build.missing_steps(data, results)] == ["reviews.py", "catalogue.py"]


def test_stops_at_the_first_error(tmp_path: Path) -> None:
    ran = []

    def run(step: build.Step, data_dir: Path, results_dir: Path) -> None:
        ran.append(step.script)
        if step.script == "metadata.py":
            raise RuntimeError("no connection")

    with pytest.raises(RuntimeError):
        build.build(tmp_path, tmp_path, run)
    assert ran == ["esci.py", "metadata.py"]
