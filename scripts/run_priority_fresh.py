"""Prospective PickBox validation on new configurations. Use a cached Opus policy."""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "win32" else "egl")
sys.dont_write_bytecode = True

from evaluate_pickbox_priority import DATA, ROOT, RULES, PickBoxPool  # noqa: E402


def save(path, record):
    data = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Conflict with existing record {path}, use a new --out")
        return
    with path.open("xb") as stream:
        stream.write(data)


def main(args):
    import numpy as np
    import torch
    import mujoco
    from indago_bigym.agent_eval import _init_agent_worker, _run_agent_chunk
    from indago_bigym.spaces import pick_box_space
    from indago_lite.search import SamplingGenerator, TorchSurrogate
    from indago_lite.surrogate import train_and_select

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    space = pick_box_space()
    original = DATA / "pick_box_opus_s2_raw_trials.json"
    old = json.loads(original.read_text(encoding="utf-8"))
    pilot = [r for t in old["random"] for r in t["records"]]
    model, meta = train_and_select(pilot, space, 0, (2, 3), (0, 1, 2))
    gen = SamplingGenerator(config_space=space, surrogate=TorchSurrogate(model),
                            rng=np.random.default_rng(937001), sample_size=1000)
    results = gen.generate(100)
    configs = [item.config.tolist() for item in results]
    scores = [item.predicted_failure for item in results]
    known = {tuple(r["config"]) for ts in old.values() for t in ts for r in t["records"]}
    if len(set(map(tuple, configs)) - known) != 100:
        raise ValueError("Encountered a duplicate configuration")
    files = [original, args.policy, Path(__file__), ROOT / "docs/indago-priority-fresh.md",
             ROOT / "src/indago_lite/pickbox_priority.py", ROOT / "src/indago_bigym/wrapper.py",
             ROOT / "src/indago_bigym/agent_eval.py", ROOT / "src/indago_lite/surrogate.py",
             ROOT / "src/indago_lite/search.py", ROOT / "scripts/evaluate_pickbox_priority.py"]
    save(out / "design.json", {
        "policy": "opus-s2", "generator_seed": 937001, "sim_seed_start": 937100,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "numpy": np.__version__, "mujoco": mujoco.__version__},
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "training": {k: meta[k] for k in ("n_total", "failures_total", "layers", "seed")},
        "configs": configs, "scores": scores,
    })
    pool = PickBoxPool(configs, scores)
    tested = {name: [] for name in RULES}
    observed = {name: {} for name in RULES}
    init = ("pick_box", str(args.policy.resolve()), space.to_dict(), None)
    with ProcessPoolExecutor(args.workers, initializer=_init_agent_worker, initargs=init) as workers:
        for step in range(10):
            batch = list(range(10*step, 10*step + 10))
            picks = {name: batch if step < 2 else
                     pool.select(batch, 5, observed[name], tested[name], rule)
                     for name, rule in RULES.items()}
            save(out / f"choices-{step}.json", picks)
            print(f"Batch {step} selections saved", flush=True)
            calls = {}
            rows = {}
            for i in batch:
                path = out / f"episode-{i:02}.json"
                if path.exists():
                    rows[i] = json.loads(path.read_bytes())
                else:
                    task = [(i, np.asarray(configs[i]), 937100 + i)]
                    calls[i] = workers.submit(_run_agent_chunk, task)
            for i, future in calls.items():
                [(idx, r)] = future.result()
                if idx != i or not np.array_equal(r["config"], configs[i]):
                    raise ValueError("Configuration mismatch")
                rows[i] = {"index": i, "seed": 937100 + i, **{k: r[k] for k in (
                    "episode_length", "failure", "severity", "failure_mode", "fell",
                    "protocol_success", "reward", "wall_s")}}
                save(out / f"episode-{i:02}.json", rows[i])
            for name, chosen in picks.items():
                tested[name].extend(chosen)
                if step < 2 or RULES[name].feedback:
                    observed[name].update({i: int(rows[i]["severity"] >= 2) for i in chosen})
            print(f"Batch {step} finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=6, type=int)
    main(parser.parse_args())
