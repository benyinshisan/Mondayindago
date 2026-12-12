"""Validate the recovery path using fixtures only, without importing the simulator."""

import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_reach_checkpoint as check
import collect_reach_checkpoint as collect


def make_fixture(src, steps):
    with zipfile.ZipFile(src / collect.MODEL, "w") as z:
        z.writestr("policy.pth", b"fixture")
        z.writestr("data", json.dumps({"num_timesteps": steps}))


def test_copy_and_conflict(tmp_path):
    dest = tmp_path / "dest"
    make_fixture(tmp_path, collect.STEPS)
    collect.collect(tmp_path, dest)
    collect.collect(tmp_path, dest)
    assert collect.sha256(dest / collect.MODEL) == collect.sha256(tmp_path / collect.MODEL)
    (dest / collect.MODEL).write_bytes(b"other")
    with pytest.raises(FileExistsError):
        collect.collect(tmp_path, dest)
    assert (dest / collect.MODEL).read_bytes() == b"other"


def test_wrong_steps(tmp_path):
    make_fixture(tmp_path, 1605632)
    with pytest.raises(ValueError):
        collect.collect(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_plan_and_missing_vecnorm(tmp_path, monkeypatch, capsys):
    make_fixture(tmp_path, collect.STEPS)
    args = ["check", "--source", str(tmp_path), "--out", str(tmp_path / "report.json")]
    monkeypatch.setattr(sys, "argv", args)
    check.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["plan_only"]
    assert [r["seed"] for r in plan["cases"]] == list(range(620000, 620010))
    assert sum(r["expected_failure"] for r in plan["cases"]) == 4
    monkeypatch.setattr(sys, "argv", [*args, "--run-trusted"])
    with pytest.raises(FileNotFoundError, match="vecnorm"):
        check.main()


def test_replay_checks_each_label(tmp_path, monkeypatch):
    make_fixture(tmp_path, collect.STEPS)
    (tmp_path / "vecnorm_1806336.pkl").write_bytes(b"fixture")
    out = tmp_path / "report.json"
    monkeypatch.setattr(
        sys, "argv", ["check", "--source", str(tmp_path), "--out", str(out), "--run-trusted"]
    )

    def simulate(model, norm, space, configs, **kwargs):
        assert len(configs) == 10 and kwargs["n_workers"] == 1 and space == "envelope"
        records = [
            {"failure": r["expected_failure"], "fell": r["expected_fell"]} for r in check.plan()
        ]
        records[0], records[1] = records[1], records[0]
        return records

    monkeypatch.setitem(
        sys.modules,
        "indago_bigym",
        SimpleNamespace(evaluate_ppo_configs=simulate, reach_target_dual_space=str),
    )
    with pytest.raises(SystemExit, match="mismatches"):
        check.main()
    assert json.loads(out.read_text())["matches"] == 8
    with pytest.raises(FileExistsError):
        check.main()
