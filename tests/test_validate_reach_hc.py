"""Offline checks for frozen PPO experiment data. No checkpoint deserialization."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import validate_reach_hc as study


def read(name):
    return json.loads((study.DEFAULT / name).read_text())


def test_trial_zero_replay():
    expected = study.fixed_rows()
    actual = read("replay.json")["rows"]
    assert len(actual) == 30
    for old, new in zip(expected, actual, strict=True):
        assert all(new[k] == v for k, v in old.items())
    assert (
        sum(r["old_failure"] == r["failure"] and r["old_fell"] == r["fell"] for r in actual) == 26
    )


def test_search_plan():
    plan = read("design.json")
    rows = plan["rows"]
    assert len(rows) == 680
    assert all("failure" not in r for r in rows)
    ids = [r["start_id"] for r in rows if r["method"] == "top"]
    assert len(set(ids)) == study.N
    for key in study.METHODS:
        group = [r for r in rows if r["method"] == key]
        assert plan["costs"][key]["scored"] == 1001 * study.N
        assert [r["seed"] for r in group] == list(range(970000, 970000 + study.N))
        if key != "sampling":
            assert [r["start_id"] for r in group] == ids
    for k in study.REGIONS:
        group = [r for r in rows if r["method"] == k]
        assert [r["seed"] for r in group] == list(range(971000, 971040))
        np.testing.assert_array_equal([r["band"] for r in group], np.repeat(study.CENTERS, 10))
        assert all(abs(r["band"] - r["score"]) < 0.025 for r in group)


def test_region_matching():
    x = np.zeros((16, 6))
    x[::2, 4] = -0.9
    x[1::2, 2] = 0.9
    scores = np.repeat(study.CENTERS, 4)
    scores[::4] += 0.001
    scores[1::4] += 0.002
    matches = list(study.match_regions(x, scores, n=1))
    assert [r[3] for r in matches] == [2, 3, 6, 7, 10, 11, 14, 15]
    with pytest.raises(ValueError, match="Insufficient"):
        list(study.match_regions(x, scores, n=3))


def test_paired_comparison_and_diversity():
    a = [{"failure": v} for v in (1, 1, 1, 0)]
    b = [{"failure": v} for v in (1, 0, 0, 0)]
    assert study.compare(a, b) == {"delta": 0.5, "wins": 2, "losses": 0, "exact_p": 0.5}
    assert study.compare(a, a)["exact_p"] == 1
    assert study.diversity(np.array([], dtype=int))["coverage"] == 0
    assert study.diversity(np.arange(5))["entropy"] == pytest.approx(1)
    assert study.diversity(np.zeros(5, dtype=int))["entropy"] == 0


def test_rebuild_summary(tmp_path):
    for key in ("design.json", "fresh.json", "replay.json", "warnings.json"):
        (tmp_path / key).write_bytes((study.DEFAULT / key).read_bytes())
    study.analyze(tmp_path)
    cleaned = json.loads((tmp_path / "sensitivity.json").read_text())
    assert cleaned["excluded_seeds"] == [970026]
    assert all(m["n"] == 99 and m["falls"] == 0 for m in cleaned["methods"].values())
    assert cleaned["fallback-top"]["wins"] == 46
    summary = json.loads((tmp_path / "summary.json").read_text())
    archived = read("summary.json")
    for k in study.METHODS:
        for field in ("n", "failures", "falls", "score", "coverage", "entropy"):
            assert summary["methods"][k][field] == pytest.approx(archived["methods"][k][field])
    for k in archived["comparisons"]:
        assert summary["comparisons"][k]["delta"] == archived["comparisons"][k]["delta"]
