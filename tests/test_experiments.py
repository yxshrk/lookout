"""The numbers in the README come from records in experiments/. Each scoring step must still print what is kept there."""

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCORES = ("benchmark/score", "benchmark/lost", "residents/detectors", "residents/second_look", "judge/key", "judge/spots",
          "drawn/measure", "drawn/pairs", "reading/check")


@pytest.mark.parametrize("name", SCORES)
def test_the_kept_result_comes_from_the_kept_record(name, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(ROOT)
    kept = ROOT / "experiments" / f"{name}.txt"
    monkeypatch.setattr(Path, "write_text", lambda self, text, *a, **k: pytest.fail(f"{self} written") if self != kept else None)
    importlib.import_module(f"experiments.{name.replace('/', '.')}").score()
    assert capsys.readouterr().out == kept.read_text()
