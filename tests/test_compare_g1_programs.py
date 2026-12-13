"""Offline checks for the common inputs and the pooled G1 report."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_g1_programs as cmp
import g1_program as g

from indago_lite.env import ConfigSpace


def test_sparse_pilot_runs_same_random_arm():
    meta = cmp.read(cmp.DATA / "flash_max" / "run.json")
    space = ConfigSpace(meta["low"], meta["high"], names=tuple(meta["axes"]))
    run = cmp.load_run("flash_max")
    sparse = [{**r, "failure": 1} for r in run["pilot"]]
    rows, info = g.search_plan(space, sparse, 24, 1000)
    assert "skipped" in info and info["pilot"]["failure"] == 64
    assert [cmp.key(r) for r in rows] == [cmp.key(r) for r in run["random"]]
    assert cmp.analyze({**run, "sampling": []}, None)["sampling"] is None


def test_invalid_excluded_from_pairs():
    run = cmp.load_run("flash_max")
    run["sampling"][4]["valid"] = False
    stats = cmp.analyze(run, None)
    assert stats["sampling"]["invalid"] == 1
    assert stats["sampling"]["failure"] == 23
    assert stats["paired"]["valid"] == 23
    assert stats["paired"]["only_sampling_failed"] == 6


def test_frozen_inputs_and_summary():
    expected = cmp.read(cmp.DATA / "comparison.json")
    pooled = cmp.read(cmp.DATA / "comparison_ppo.json")["cases"]
    ppo = {cmp.key(r): r for r in pooled}
    assert len(ppo) == len(pooled)
    common = cmp.load_run("flash_max")
    assert set(expected) == set(cmp.DEFAULT)
    seen = set()
    for name in cmp.DEFAULT:
        run = cmp.load_run(name)
        for arm in ("random", "pilot"):
            assert [cmp.key(r) for r in run[arm]] == [cmp.key(r) for r in common[arm]]
        for arm in ("random", "sampling"):
            seen.update(cmp.key(r) for r in run[arm])
        stats = cmp.analyze(run, ppo)
        if name != "flash_max":
            assert len(run["transfer"]) == 12
            assert stats["transfer"] == expected[name]["transfer"]
        for arm in ("random", "sampling"):
            if not run[arm]:
                assert expected[name][arm] is None
                continue
            for metric in ("failure", "success", "invalid", "ppo_solved_program_failed"):
                assert stats[arm][metric] == expected[name][arm][metric]
            assert stats[arm]["success_wilson95"] == pytest.approx(
                expected[name][arm]["success_wilson95"]
            )
        assert stats.get("paired") == expected[name].get("paired")
        assert g.critical(run["random"] + run["sampling"], 5) == cmp.read(
            cmp.DATA / name / "counterexamples.json"
        )
    assert seen == set(ppo)
