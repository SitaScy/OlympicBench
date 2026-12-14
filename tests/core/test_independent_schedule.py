"""Prevent repeated nominal attempts from counting as independent runs."""

import json
import runpy
from pathlib import Path

import pytest

_runner = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/check_robustness.py"))
read_schedule = _runner["read_schedule"]
schedule = _runner["schedule"]

PUBLIC = (0, 101, 202, 303, 404)


def test_builtin_and_external_schedules_keep_order(tmp_path):
    assert read_schedule(None, PUBLIC) == schedule()
    seeds = list(range(150, 100, -1))
    seeds[-1] = 900
    path = tmp_path / "seeds.json"
    path.write_text(json.dumps(seeds))
    assert read_schedule(path, PUBLIC) == seeds


@pytest.mark.parametrize("extra", [0, 101, 49, True, 0.25, -5, 2**31, "500", None])
def test_invalid_schedule(tmp_path, extra):
    path = tmp_path / "seeds.json"
    path.write_text(json.dumps([*range(1, 50), extra]))
    with pytest.raises(ValueError):
        read_schedule(path, PUBLIC)
