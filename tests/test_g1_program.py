"""Offline regression tests for the G1 program experiment, without executing model code."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from indago_lite.env import ConfigSpace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import g1_program as g

RUN = ROOT / "results/bigym2/g1_program/flash_max"


def read(name):
    return json.loads((RUN / name).read_text(encoding="utf-8"))


def test_generation_and_frozen_artifacts():
    folder = g.PROMPT.parent / "flash_max"
    meta = json.loads((folder / "generation.json").read_text())
    code = (folder / "policy.py").read_bytes()
    assert meta["policy_sha256"] == g.digest(code) == read("run.json")["policy_sha256"]
    assert meta["prompt_sha256"] == g.digest(g.PROMPT.read_bytes())
    response = {"type": "text", "part": {"text": "```python\n" + code.decode() + "```"}}
    assert g.extract([{"type": "reasoning"}, response]) == code
    with pytest.raises(ValueError):
        g.extract([response, response])
    with pytest.raises(ValueError):
        g.extract([{"type": "tool_use"}, response])
    with pytest.raises(ValueError):
        g.extract([{"type": "text", "part": {"text": "class Policy: pass"}}])


def test_g1_search_inputs():
    m = read("run.json")
    space = ConfigSpace(m["low"], m["high"], names=tuple(m["axes"]))
    pilot = read("pilot.json")
    plan = g.pilot_plan(space, m["pilot"])
    assert plan == read("pilot_plan.json")
    for r, s in zip(pilot, plan, strict=True):
        assert all(r[k] == v for k, v in s.items())
    rng = np.random.default_rng(28002)
    rows = read("search.json")
    assert len(rows) == 2 * m["budget_per_arm"]
    assert {r["seed"] for r in rows}.isdisjoint(r["seed"] for r in pilot)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        pool = space.sample(m["candidates"], rng)
        assert a["seed"] == b["seed"]
        np.testing.assert_array_equal(a["config"], pool[0])
        assert np.any(np.all(pool == b["config"], axis=1))
    for row in rows + pilot:
        np.testing.assert_allclose(
            row["targets_m"],
            np.array([[0.45, 0.2, 0.8], [0.45, -0.2, 0.8]]) + np.reshape(row["config"], (2, 3)),
            atol=1e-6,
        )
    assert {
        k: g.summarize([r for r in rows if r["arm"] == k]) for k in ("sampling", "random")
    } == read("summary.json")
    assert g.critical(rows, 5) == read("counterexamples.json")


def test_critical_order_and_invalid_simulation():
    base = {
        "failure": 1,
        "arm": "sampling",
        "valid": True,
        "severity": 1,
        "mode": "timeout_or_miss",
        "closest_simultaneous_error_m": 0.15,
        "config": [0.0] * 6,
    }
    fall = {**base, "severity": 3, "mode": "fall", "config": [0.1] * 6}
    invalid = {**fall, "valid": False, "failure": None, "severity": None}
    rows = [base, {**base, "config": [0.001] * 6}, invalid, fall]
    assert g.critical(rows, 5) == [fall, base]
    assert g.summarize(rows) == {"n": 4, "invalid": 1, "success": 0, "failure": 3, "fall": 1}


def test_bad_actions_never_step():
    env = g.GoalObservation(type("Dummy", (), {"info": {}})(), None)
    for a in (np.zeros(19), np.full(20, np.nan)):
        with pytest.raises(ValueError):
            env.step(a)


def test_single_axis_diagnosis_and_feasibility():
    meta = read("run.json")
    space = ConfigSpace(meta["low"], meta["high"], names=tuple(meta["axes"]))
    source = read("counterexamples.json")[0]
    plan = g.contrast_plan(space, read("pilot.json"), source)
    observed = read("contrast_sampling-013.json")
    assert plan == read("contrast_sampling-013_plan.json")
    for i, (item, record) in enumerate(zip(plan, observed, strict=True)):
        assert all(record[k] == v for k, v in item.items())
        assert item["seed"] == source["seed"]
        if i >= 2:
            base = plan[1 if item["arm"] == "insert" else 0]
            diff = np.flatnonzero(np.subtract(base["config"], item["config"]))
            assert diff.tolist() == [meta["axes"].index(item["axis"])]
    cases = {r["id"]: r for r in read("search.json") + observed}
    ppo = read("feasibility_sampling-013.json")["cases"]
    assert len(ppo) == 37
    for r in ppo:
        old = cases[r["id"]]
        assert r["config"] == old["config"] and r["seed"] == old["seed"]
        assert r["program_failure"] == old["failure"]
    assert sum(r["id"].startswith("sampling-") and not r["ppo_failure"] for r in ppo) == 12


def test_generation_never_executes_response(monkeypatch, tmp_path):
    from types import SimpleNamespace

    code = "raise RuntimeError()\nclass Policy:\n def reset(self,obs,tools): pass\n def act(self,obs,tools): pass\n"

    def fake(cmd, **kwargs):
        assert (Path(kwargs["cwd"]) / "prompt.md").read_bytes() == g.PROMPT.read_bytes()
        assert "example/model#max" in cmd and "--auto" not in cmd
        return SimpleNamespace(stdout=json.dumps({"type": "text", "part": {"text": code}}))

    monkeypatch.setattr(g.shutil, "which", lambda name: "opencode")
    monkeypatch.setattr(g.subprocess, "run", fake)
    args = SimpleNamespace(out=tmp_path / "new", model="example/model#max", timeout=15)
    g.generate(args)
    assert (args.out / "policy.py").read_bytes() == code.encode()
    with pytest.raises(FileExistsError):
        g.generate(args)
