"""Generate, freeze and test a Python controller in the BiGym 2.0 G1 simulator."""

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PROMPT = ROOT / "experiments/g1_program/prompt.md"
TASK = "reach_target_dual"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def extract(events):
    text = []
    for event in events:
        kind = event.get("type")
        if kind == "error":
            raise RuntimeError("OpenCode reported an error. Check model and variant.")
        if kind in ("tool_use", "tool_call"):
            raise ValueError("Expected a code-only response")
        if kind == "text":
            text.append(event["part"]["text"])
    answer = "".join(text).strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", answer, flags=re.DOTALL | re.IGNORECASE)
    if len(blocks) > 1:
        raise ValueError("Multiple code blocks")
    code = (blocks[0] if blocks else answer).strip() + "\n"
    tree = ast.parse(code)
    classes = [x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "Policy"]
    if len(classes) != 1 or not {"reset", "act"} <= {
        x.name for x in classes[0].body if isinstance(x, ast.FunctionDef)
    }:
        raise ValueError("Expected Policy.reset and Policy.act")
    return code.encode()


def generate(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    exe = shutil.which("opencode")
    if not exe or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.#-]+", args.model):
        raise ValueError("Need OpenCode and a provider/model identifier")
    # Target the CLI directly where possible so timeouts do not leave a child
    # holding the stdout pipe of a terminated npm .cmd wrapper.
    native = Path(exe).parent / "node_modules/@opencode/cli/bin/opencode.exe"
    if os.name == "nt" and exe.lower().endswith(".cmd") and native.is_file():
        exe = str(native)
    with tempfile.TemporaryDirectory() as wd:
        shutil.copyfile(PROMPT, Path(wd) / "prompt.md")
        command = [
            exe,
            "run",
            *(["--standalone"] if getattr(args, "standalone", False) else []),
            "--model",
            args.model,
            "--format",
            "json",
            "--file",
            "prompt.md",
            "Return only the requested Python code. No tool calls.",
        ]
        proc = subprocess.run(
            command,
            cwd=wd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            timeout=args.timeout,
            check=True,
        )
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    code = extract(events)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "policy.py").write_bytes(code)
    save(
        args.out / "generation.json",
        {
            "requested_model": args.model,
            "usage": [e["part"].get("tokens", {}) for e in events if e["type"] == "step_finish"],
            "prompt_sha256": digest(PROMPT.read_bytes()),
            "policy_sha256": digest(code),
        },
    )
    print("Review policy.py before executing. SHA256", digest(code))


class GoalObservation:
    """Explicitly privileged dual-target task. Keep the upstream image protocol untouched."""

    def __init__(self, local, wrapper):
        self.local = local
        self.wrapper = wrapper
        self.info = local.info

    def hold_action(self):
        return self.local.hold_action()

    def ik(self, **kwargs):
        return self.local.ik(**kwargs)

    def augment(self, obs):
        return {
            **obs,
            "left_target_pos": self.goals[0].copy(),
            "right_target_pos": self.goals[1].copy(),
        }

    def reset(self, seed):
        obs = self.local.reset(seed)
        self.goals = np.array([t.get_position() for t in self.wrapper.inner_env.targets])
        self.closest = float("inf")
        self.streak = self.longest = 0
        return self.augment(obs)

    def step(self, raw):
        if raw.shape != (20,) or not np.isfinite(raw).all():
            raise ValueError("Each action must have 20 finite values")
        obs, reward, done, info = self.local.step(raw)
        hands = np.array([obs["left_hand_pos"], obs["right_hand_pos"]])
        self.errors = np.linalg.norm(hands - self.goals, axis=1)
        worst = float(max(self.errors))
        self.closest = min(self.closest, worst)
        self.streak = self.streak + 1 if worst <= self.wrapper.inner_env.reach_tolerance else 0
        self.longest = max(self.longest, self.streak)
        return self.augment(obs), reward, done, info


def worker_init(code):
    import atexit

    from indago_bigym import ConfigurableBiGymWrapper, reach_target_dual_space
    from indago_bigym.agent_eval import _close_envtools

    scope = {"__name__": "reviewed_policy"}
    # indago_bigym first adds BIGYM2_PATH for spawned workers.
    from bigym.loco.agent.cli import EnvToolsConfig
    from bigym.loco.agent.envtools import EnvTools, LocalEnv

    # Execute only the reviewed bytes, never a cached .pyc or a file reopened later.
    exec(compile(code, "policy.py", "exec"), scope)  # noqa: S102
    et = EnvTools(TASK, EnvToolsConfig(interface="tools"))
    atexit.register(_close_envtools, et)
    wrap = ConfigurableBiGymWrapper(TASK, reach_target_dual_space(), loco_env=et.outer)
    global _STATE
    _STATE = (et, GoalObservation(LocalEnv(et), wrap), wrap, scope["Policy"])


def run_case(case):
    from indago_bigym.agent_eval import _run_agent_episode

    et, env, wrap, policy = _STATE
    rec, _ = _run_agent_episode(et, env, wrap, policy(), np.array(case["config"]), case["seed"])
    reason = et.outer.last_truncation_reason()
    valid = reason != "physics_error" and rec["spawn_clear"]
    return {
        **case,
        "valid": valid,
        "termination": rec["termination"],
        "truncation": reason,
        "failure": int(rec["failure"]) if valid else None,
        "mode": rec["failure_mode"] if valid else "invalid_simulation",
        "severity": int(rec["severity"]) if valid else None,
        "steps": int(rec["episode_length"]),
        "max_tilt_rad": float(rec["max_tilt_rad"]),
        "targets_m": env.goals.tolist(),
        "closest_simultaneous_error_m": env.closest,
        "end_errors_m": env.errors.tolist(),
        "longest_hold": env.longest,
    }


def case(arm, i, x, seed):
    return {"id": f"{arm}-{i:03d}", "arm": arm, "config": x.tolist(), "seed": seed}


def pilot_plan(space, n):
    from scipy.stats.qmc import LatinHypercube

    x = LatinHypercube(d=space.dim, seed=28001).random(n)
    return [
        case("pilot", i, c, 281000 + i)
        for i, c in enumerate(space.low + x * (space.high - space.low))
    ]


def random_plan(space, n, candidates):
    """First candidate from each pool, also available without a usable classifier."""
    rng = np.random.default_rng(28002)
    return [case("random", i, space.sample(candidates, rng)[0], 282000 + i) for i in range(n)]


def search_plan(space, rows, n, candidates):
    import torch

    from indago_lite.search import SamplingGenerator, TorchSurrogate
    from indago_lite.surrogate import train_and_select

    torch.set_num_threads(1)
    valid = [r for r in rows if r["valid"]]
    if len(valid) < 20 or min(sum(r["failure"] == i for r in valid) for i in (0, 1)) < 3:
        return random_plan(space, n, candidates), {
            "skipped": "Need at least 20 valid pilots and 3 examples of each class",
            "pilot": summarize(rows),
        }
    model, meta = train_and_select(
        valid, space, filter_percent=0, layer_options=(1, 2), seeds=(0, 1)
    )
    generator = SamplingGenerator(
        space, TorchSurrogate(model), sample_size=candidates, rng=np.random.default_rng(28002)
    )
    # Couple the random baseline to the first candidate from each identical pool.
    baseline = random_plan(space, n, candidates)
    plan = []
    for i, selected in enumerate(generator.generate(n)):
        plan.append(baseline[i])
        plan.append(
            {
                **case("sampling", i, selected.config, 282000 + i),
                "predicted": selected.predicted_failure,
            }
        )
    return plan, meta


def summarize(rows):
    valid = [r for r in rows if r["valid"]]
    return {
        "n": len(rows),
        "invalid": len(rows) - len(valid),
        "success": sum(r["failure"] == 0 for r in valid),
        "failure": sum(r["failure"] for r in valid),
        "fall": sum(r["mode"] == "fall" for r in valid),
    }


def critical(rows, k):
    # First severity, then largest simultaneous miss; avoid near-duplicate configurations.
    bad = [r for r in rows if r["arm"] == "sampling" and r["valid"] and r["failure"]]
    bad.sort(key=lambda r: (r["severity"], r["closest_simultaneous_error_m"]), reverse=True)
    keep = []
    for row in bad:
        if all(np.linalg.norm(np.subtract(row["config"], r["config"])) >= 0.08 for r in keep):
            keep.append(row)
            if len(keep) == k:
                break
    return keep


def contrast_plan(space, pilot, failed):
    """Cross each coordinate between two observed cases, fixing the failure seed."""
    bad = np.array(failed["config"])
    good = min(
        (r for r in pilot if r["valid"] and not r["failure"]),
        key=lambda r: np.linalg.norm(space.normalize(r["config"]) - space.normalize(bad)),
    )
    ref = np.array(good["config"])
    seed = failed["seed"]
    plan = [case("failure", 0, bad, seed), case("reference", 0, ref, seed)]
    for i, axis in enumerate(space.names):
        for a, b, t in ((ref, bad, "insert"), (bad, ref, "restore")):
            x = a.copy()
            x[i] = b[i]
            plan.append({**case(t, i, x, seed), "axis": axis})
    return [{**r, "source": failed["id"], "reference": good["id"]} for r in plan]


def transfer_plan(space):
    """Previously recorded DeepSeek failures solved by the reference PPO."""
    base = ROOT / "results/bigym2/g1_program/flash_max"
    checked = json.loads((base / "feasibility_sampling-013.json").read_text())["cases"]
    plan = []
    for row in checked:
        if (
            row["id"].startswith("sampling-")
            and row["program_failure"] == 1
            and row["ppo_failure"] == 0
            and row["ppo_termination"] == "success"
        ):
            if not space.contains(np.array(row["config"])):
                raise ValueError("Transfer case outside envelope")
            plan.append(
                {
                    **case("transfer", len(plan), np.array(row["config"]), row["seed"]),
                    "source": row["id"],
                }
            )
    if len(plan) != 12:
        raise ValueError("Unexpected transfer benchmark size")
    return plan


def run(args, code):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from indago_bigym import reach_target_dual_space

    space = reach_target_dual_space()
    out = args.out

    def evaluate(plan, name):
        save(out / (name + "_plan.json"), plan)
        t = time.perf_counter()
        rows = list(pool.map(run_case, plan))
        save(out / (name + ".json"), rows)
        print(name, summarize(rows), round(time.perf_counter() - t, 2), "s", flush=True)
        return rows

    if args.action in ("replay", "contrast", "transfer"):
        meta = json.loads((out / "run.json").read_text())
        if meta["policy_sha256"] != digest(code):
            raise ValueError("Wrong policy for this run")
        if args.action == "transfer":
            with ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=get_context("spawn"),
                initializer=worker_init,
                initargs=(code,),
            ) as pool:
                evaluate(transfer_plan(space), "transfer")
            return
        rows = json.loads((out / "search.json").read_text())
        old = next((r for r in rows if r["id"] == args.case), None)
        if old is None:
            raise ValueError("Unknown case ID")
        if not space.contains(np.array(old["config"])):
            raise ValueError("Outside envelope")
        if args.action == "contrast":
            if not old["valid"] or not old["failure"]:
                raise ValueError("Choose a valid failure")
            pilot = json.loads((out / "pilot.json").read_text())
            plan = contrast_plan(space, pilot, old)
            with ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=get_context("spawn"),
                initializer=worker_init,
                initargs=(code,),
            ) as pool:
                evaluate(plan, "contrast_" + old["id"])
            return
        worker_init(code)
        rec = run_case({k: old[k] for k in ("id", "config", "seed", "arm")})
        print(json.dumps(rec, indent=2))
        if any(rec[k] != old[k] for k in ("valid", "failure", "mode", "steps")):
            raise RuntimeError("Replay differs from archived case")
        return

    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "run.json",
        {
            "task": TASK,
            "interface": "tools + privileged goal coordinates",
            "policy_sha256": digest(code),
            "pilot": args.pilot,
            "budget_per_arm": args.budget,
            "candidates": args.candidates,
            "workers": args.workers,
            "axes": space.names,
            "low": space.low.tolist(),
            "high": space.high.tolist(),
        },
    )
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=get_context("spawn"),
        initializer=worker_init,
        initargs=(code,),
    ) as pool:
        if args.action == "smoke":
            evaluate([case("center", 0, np.zeros(6), 280000), *pilot_plan(space, 3)], "smoke")
            return
        pilot = evaluate(pilot_plan(space, args.pilot), "pilot")
        t = time.perf_counter()
        plan, meta = search_plan(space, pilot, args.budget, args.candidates)
        save(out / "surrogate.json", {"seconds": time.perf_counter() - t, "meta": meta})
        rows = evaluate(plan, "search")
        summary = {
            arm: summarize([r for r in rows if r["arm"] == arm]) for arm in ("random", "sampling")
        }
        if "skipped" in meta:
            summary["sampling"] = {"skipped": meta["skipped"]}
        print(summary, flush=True)
        save(out / "summary.json", summary)
        counter = critical(rows, 5)
        save(out / "counterexamples.json", counter)
        for r in counter:
            print("replay --case", r["id"], "mode", r["mode"], flush=True)


def feasibility(args):
    """One-sided check: a success is evidence that the same goals can be reached."""
    from indago_bigym import evaluate_ppo_configs, reach_target_dual_space

    if not args.trusted_ppo_dir or not re.fullmatch(r"sampling-[0-9]+", args.case or ""):
        raise ValueError("Specify --trusted-ppo-dir and --case sampling-NNN")
    model = args.trusted_ppo_dir / "ppo_reach_1806336.zip"
    norm = args.trusted_ppo_dir / "vecnorm_1806336.pkl"
    hashes = {p.name: digest(p.read_bytes()) for p in (model, norm)}
    dest = args.out / f"feasibility_{args.case}.json"
    if dest.exists():
        raise FileExistsError(dest)
    rows = [r for r in json.loads((args.out / "search.json").read_text()) if r["arm"] == "sampling"]
    # The original failure is already among the search results.
    rows.extend(json.loads((args.out / f"contrast_{args.case}.json").read_text())[1:])
    space = reach_target_dual_space()
    configs = np.array([r["config"] for r in rows])
    if not all(space.contains(x) for x in configs):
        raise ValueError("Config outside test envelope")
    obs = evaluate_ppo_configs(
        model,
        norm,
        space,
        configs,
        seeds=[r["seed"] for r in rows],
        episode_length=7000,
        n_workers=args.workers,
    )
    checks = [
        {
            "id": r["id"],
            "config": r["config"],
            "seed": r["seed"],
            "program_failure": r["failure"],
            "ppo_failure": int(o["failure"]),
            "ppo_steps": int(o["episode_length"]),
            "ppo_termination": o["termination"],
        }
        for r, o in zip(rows, obs, strict=True)
    ]
    save(dest, {"sha256": hashes, "cases": checks})
    print("Successful PPO cases:", [r["id"] for r in checks if not r["ppo_failure"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["generate", "smoke", "test", "replay", "contrast", "feasibility", "transfer"],
    )
    parser.add_argument("--trusted-ppo-dir", type=Path)
    parser.add_argument("--model", default="opencode/deepseek-v4.1-flash-free#max")
    parser.add_argument(
        "--standalone", action="store_true", help="Use a private OpenCode server for generation"
    )
    parser.add_argument(
        "--timeout", type=int, default=600, help="OpenCode generation timeout (seconds)"
    )
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--reviewed-sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--pilot", type=int, default=64)
    parser.add_argument("--candidates", type=int, default=1000)
    parser.add_argument("--case")
    args = parser.parse_args()
    if args.action == "generate":
        generate(args)
        return
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    if args.action == "feasibility":
        feasibility(args)
        return
    if not args.policy or not args.reviewed_sha256:
        parser.error(
            "Review the Python code before executing it and supply --policy and --reviewed-sha256"
        )
    code = args.policy.read_bytes()
    if args.reviewed_sha256 != digest(code):
        parser.error("Policy changed since review")
    if args.action in ("replay", "contrast") and not args.case:
        parser.error("Need --case for replay or contrast")
    if min(args.workers, args.budget, args.candidates) < 1 or args.pilot < 20:
        parser.error("Need positive budgets, workers and at least 20 pilot cases")
    run(args, code)


if __name__ == "__main__":
    main()
