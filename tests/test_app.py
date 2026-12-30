"""Explorer figure lifetime with real Gradio and Matplotlib, no search model."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def make_candidate(complexity, loss, equation):
    return {"complexity": complexity, "loss": loss, "equation": equation,
            "rho_new_orbits": loss, "rho_later_times": loss,
            "dimensions": {"consistent": True}, "matches": "synthetic"}


@pytest.fixture
def explorer(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    pytest.importorskip("gradio")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import app

    runs = [{"dataset": dataset, "noise": noise, "seed": 0,
             "candidates": [make_candidate(1, 0.1, "1"), make_candidate(2, 0.01, "x")],
             "true_invariants": {"energy": {"new_orbits": 0.02},
                                 "angular_momentum": {"new_orbits": 0.03}},
             "polynomial": {"rho_new_orbits": 0.04}}
            for dataset, noise in (("A", 0.0), ("B", 0.01))]
    monkeypatch.setattr(app, "RUNS", runs)
    monkeypatch.setattr(app, "RUNS_R", [])
    monkeypatch.setattr(app, "RL", {})

    def sample(offset):
        time = np.tile([0.0, 1.0], 4)
        orbit = np.repeat(np.arange(4), 2)
        return SimpleNamespace(t=time, orbit=orbit, X=(time + orbit + offset)[:, None])

    monkeypatch.setattr(app, "simulate", lambda **kwargs: sample(0))
    monkeypatch.setattr(app, "fixed_L_orbits", lambda *args, **kwargs: sample(10))
    monkeypatch.setattr(app, "to_sympy", lambda _: {"fn": lambda X: X[:, 0]})

    # Even a failing regression must not leave its own figures open for other tests.
    before = set(app.plt.get_fignums())
    try:
        yield app
    finally:
        for number in set(app.plt.get_fignums()) - before:
            app.plt.close(number)


def test_show_closes_each_figure_but_leaves_it_renderable(explorer):
    existing = explorer.plt.figure()
    before = set(explorer.plt.get_fignums())
    # Repeated setting changes used to retain every previous plot in pyplot.
    for i in range(25):
        dataset, noise, offset = ("A: generic orbits", 0.0, 0) if i % 2 == 0 else (
            "B: equal angular momentum", 0.01, 10)
        text, figure, rows = explorer.show(dataset, noise)
        assert "`x`" in text
        assert len(rows) == 2
        assert rows[1][1] == "x"
        ax = figure.axes[0]
        assert len(ax.lines) == 4
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), [offset, offset + 1])
        if i in (0, 1, 24):
            image = BytesIO()
            figure.savefig(image, format="png")
            assert image.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
    assert set(explorer.plt.get_fignums()) == before
    assert explorer.plt.fignum_exists(existing.number)


def test_show_closes_figure_on_plotting_failure(explorer, monkeypatch):
    existing = explorer.plt.figure()
    before = set(explorer.plt.get_fignums())

    def fail(_):
        raise RuntimeError("synthetic plot failure")

    monkeypatch.setattr(explorer, "to_sympy", fail)
    with pytest.raises(RuntimeError, match="synthetic plot failure"):
        explorer.show("A: generic orbits", 0.0)
    assert set(explorer.plt.get_fignums()) == before
    assert explorer.plt.fignum_exists(existing.number)


def test_show_with_no_run_does_not_create_figure(explorer):
    before = set(explorer.plt.get_fignums())
    assert explorer.show("A: generic orbits", 0.5) == ("No run for this setting.", None, [])
    assert set(explorer.plt.get_fignums()) == before


def test_show_without_valid_candidate_closes_empty_plot(explorer):
    explorer.RUNS[0]["candidates"] = []
    before = set(explorer.plt.get_fignums())
    text, figure, rows = explorer.show("A: generic orbits", 0.0)
    assert text == "No valid candidate."
    assert rows == []
    assert not figure.axes[0].lines
    assert set(explorer.plt.get_fignums()) == before
