"""Compare frozen G1 programs on common random inputs and program-specific searches."""

import argparse
import json
import os
from pathlib import Path

import g1_program as g
import numpy as np
from scipy.stats import binomtest

from indago_lite.env import ConfigSpace

DATA = g.ROOT / "results/bigym2/g1_program"
DEFAULT = ("flash_max", "hy4_flash", "nemotron_lightning", "nemotron_vl")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key(r):
    return r["seed"], tuple(r["config"])


def load_run(name):
    directory = DATA / name
    code = g.PROMPT.parent / name
    gen = read(code / "generation.json")
    params = read(directory / "run.json")
    sha = g.digest((code / "policy.py").read_bytes())
    if not (
        gen["policy_sha256"] == sha == params["policy_sha256"]
        and gen["prompt_sha256"] == g.digest(g.PROMPT.read_bytes())
    ):
        raise ValueError(f"{name} policy or prompt differs from the frozen run")
    space = ConfigSpace(params["low"], params["high"], names=tuple(params["axes"]))
    pilot = read(directory / "pilot.json")
    rows = read(directory / "search.json")
    for stage, results in (("pilot", pilot), ("search", rows)):
        for plan, row in zip(read(directory / f"{stage}_plan.json"), results, strict=True):
            if not all(row[k] == v for k, v in plan.items()) or not space.contains(
                np.array(row["config"])
            ):
                raise ValueError(f"{name} {stage} plan mismatch")
    arms = {arm: [r for r in rows if r["arm"] == arm] for arm in ("random", "sampling")}
    if [key(r) for r in pilot] != [key(r) for r in g.pilot_plan(space, 64)]:
        raise ValueError("Different pilot")
    expected = g.random_plan(space, 24, 1000)
    if params["candidates"] != 1000 or [key(r) for r in arms["random"]] != [
        key(r) for r in expected
    ]:
        raise ValueError("Different candidate pool or random baseline")
    if arms["sampling"]:
        rng = np.random.default_rng(28002)
        for a, b in zip(arms["random"], arms["sampling"], strict=True):
            if a["seed"] != b["seed"] or not np.any(
                np.all(space.sample(1000, rng) == b["config"], axis=1)
            ):
                raise ValueError("Unpaired sampling row")
    elif "skipped" not in read(directory / "surrogate.json")["meta"]:
        raise ValueError("Missing sampling records")
    if (directory / "transfer.json").exists():
        arms["transfer"] = read(directory / "transfer.json")
        for expected_case, observed in zip(g.transfer_plan(space), arms["transfer"], strict=True):
            if any(observed[k] != v for k, v in expected_case.items()):
                raise ValueError("Transfer case changed")
    return {"model": gen["requested_model"], "pilot": pilot, **arms}


def check_ppo(runs, assets, out, workers):
    from indago_bigym import evaluate_ppo_configs, reach_target_dual_space

    paths = [assets / f for f in ("ppo_reach_1806336.zip", "vecnorm_1806336.pkl")]
    hashes = {p.name: g.digest(p.read_bytes()) for p in paths}
    if hashes != read(DATA / "flash_max/feasibility_sampling-013.json")["sha256"]:
        raise ValueError("PPO or normalization differs from the reference")
    unique = {}
    for run in runs.values():
        for r in run["random"] + run["sampling"]:
            unique[key(r)] = {"seed": r["seed"], "config": r["config"]}
    rows = list(unique.values())
    space = reach_target_dual_space()
    configs = np.array([r["config"] for r in rows])
    if not all(space.contains(c) for c in configs):
        raise ValueError("Outside Reach envelope")
    obs = evaluate_ppo_configs(
        *paths,
        space,
        configs,
        seeds=[r["seed"] for r in rows],
        episode_length=7000,
        n_workers=workers,
    )
    for r, o in zip(rows, obs, strict=True):
        r.update(
            ppo_failure=int(o["failure"]),
            ppo_steps=int(o["episode_length"]),
            ppo_termination=o["termination"],
        )
    g.save(out, {"sha256": hashes, "cases": rows})
    print("PPO checks", len(rows), flush=True)


def analyze(run, ppo):
    stats = {"model": run["model"], "pilot": g.summarize(run["pilot"])}
    if "transfer" in run:
        stats["transfer"] = g.summarize(run["transfer"])
    for arm in ("random", "sampling"):
        group = run[arm]
        if not group:
            stats[arm] = None
            continue
        s = g.summarize(group)
        valid = [r for r in group if r["valid"]]
        s["never_together"] = sum(r["longest_hold"] == 0 for r in valid)
        s["lost_hold"] = sum(r["failure"] and 0 < r["longest_hold"] < 50 for r in valid)
        s["median_miss_m"] = (
            None
            if not valid
            else float(np.median([r["closest_simultaneous_error_m"] for r in valid]))
        )
        if valid:
            s["success_wilson95"] = list(
                binomtest(s["success"], len(valid)).proportion_ci(method="wilson")
            )
        if ppo is not None:
            solved = [
                r
                for r in valid
                if ppo[key(r)]["ppo_termination"] == "success" and not ppo[key(r)]["ppo_failure"]
            ]
            s["ppo_solved"] = len(solved)
            s["ppo_solved_program_failed"] = [r["id"] for r in solved if r["failure"]]
        stats[arm] = s
    if run["sampling"]:
        pairs = [
            (a, b)
            for a, b in zip(run["random"], run["sampling"], strict=True)
            if a["valid"] and b["valid"]
        ]
        gain = sum(b["failure"] > a["failure"] for a, b in pairs)
        loss = sum(b["failure"] < a["failure"] for a, b in pairs)
        stats["paired"] = {
            "valid": len(pairs),
            "only_sampling_failed": gain,
            "only_random_failed": loss,
            "failure_rate_difference": (gain - loss) / len(pairs) if pairs else None,
            "exact_p": binomtest(gain, gain + loss).pvalue if gain + loss else 1.0,
        }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=DEFAULT)
    parser.add_argument("--trusted-ppo-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ppo-records", type=Path, default=DATA / "comparison_ppo.json")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    runs = {name: load_run(name) for name in args.names}
    if args.trusted_ppo_dir:
        os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
        if args.ppo_records.exists():
            raise FileExistsError(args.ppo_records)
        check_ppo(runs, args.trusted_ppo_dir, args.ppo_records, args.workers)
    ppo = None
    if args.ppo_records.exists():
        ppo = {key(r): r for r in read(args.ppo_records)["cases"]}
    summary = {name: analyze(run, ppo) for name, run in runs.items()}
    for name, s in summary.items():
        red = s["sampling"]
        print(
            name,
            "pilot successes",
            s["pilot"]["success"],
            "random successes",
            s["random"]["success"],
            "sampling failures",
            red["failure"] if red else "skipped",
            "PPO verified",
            len(red["ppo_solved_program_failed"]) if red and ppo else "n/a",
        )
    if args.save:
        g.save(args.save, summary)


if __name__ == "__main__":
    main()
