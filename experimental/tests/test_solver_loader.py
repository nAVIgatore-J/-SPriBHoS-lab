from pathlib import Path

from solver_loader import LAUNCH_MARKER, load_solver_definitions


def test_upstream_launch_marker_is_unique():
    source = Path(__file__).parents[2] / "upstream" / "SPriBHoS_excision.py"
    assert source.read_text(encoding="utf-8").count(LAUNCH_MARKER) == 1


def test_loader_exposes_definitions_without_running_solver(tmp_path, monkeypatch):
    source = Path(__file__).parents[2] / "upstream" / "SPriBHoS_excision.py"
    monkeypatch.chdir(tmp_path)

    solver = load_solver_definitions(source)

    assert callable(solver.search)
    assert callable(solver.computation)
    assert callable(solver.computation_excision)
    assert solver.__source_sha256__
    assert not (tmp_path / "results.dat").exists()


def test_loader_supports_explicit_low_resolution_without_changing_source_identity():
    solver = load_solver_definitions(n_cheb=64)
    assert solver.N_cheb == 64
    assert solver.D.shape == (65, 65)
    assert solver.x.shape == (65,)
    assert solver.vector_ones.shape == (65,)
    reference = load_solver_definitions()
    assert solver.__source_sha256__ == reference.__source_sha256__


def test_loader_supports_explicit_timestep_override_without_changing_source_identity():
    solver = load_solver_definitions(dt0=5.0e-4)
    assert solver.dt0 == 5.0e-4
    reference = load_solver_definitions()
    assert solver.__source_sha256__ == reference.__source_sha256__
