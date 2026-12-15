import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "significance", Path(__file__).parent.parent / "scripts" / "significance.py")
significance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(significance)


def test_mcnemar_exact():
    assert significance.mcnemar_exact(0, 0) == 1.0
    assert significance.mcnemar_exact(10, 10) == 1.0
    assert significance.mcnemar_exact(0, 10) < 0.01  # one run wins every disagreement
    assert 0.05 < significance.mcnemar_exact(40, 55) < 0.2
