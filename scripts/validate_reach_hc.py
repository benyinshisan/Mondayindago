"""Issue #29. Frozen PPO replay, paired search and matched-score diagnostics."""

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "results/bigym2/reach_target_dual"
ASSETS = ROOT / "data/bigym2/reach_rl"
DEFAULT = DATA / "issue29_ppo"
MODEL = ASSETS / "ppo_reach_1806336.zip"
NORM = ASSETS / "vecnorm_1806336.pkl"
METHODS = ("top", "fallback", "uniform_round", "uniform", "random_full", "sampling")
OLD = ("random", "hc_saliency_fail", "sampling")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def fixed_rows():
    archived = json.loads((DATA / "raw_envelope_trials.json").read_text())
    return [
        {
            "method": key,
            "slot": i,
            "seed": 620000 + i,
            "config": r["config"],
            "old_failure": r["failure"],
            "old_length": r["episode_length"],
            "old_fell": r["fell"],
        }
        for key in OLD
        for i, r in enumerate(archived[key][0]["records"])
    ]


def execute(rows, path, workers):
    from indago_bigym import evaluate_ppo_configs, reach_target_dual_space

    if path.exists():
        raise FileExistsError(path)
    for f in MODEL, NORM:
        if not f.is_file():
            raise FileNotFoundError(f)
    space = reach_target_dual_space()
    configs = np.array([r["config"] for r in rows])
    assert all(space.contains(c) for c in configs)
    start = time.perf_counter()
    results = evaluate_ppo_configs(
        MODEL,
        NORM,
        space,
        configs,
        [r["seed"] for r in rows],
        episode_length=7000,
        n_workers=workers,
    )
    for r, obs in zip(rows, results, strict=True):
        r.update(
            failure=int(obs["failure"]),
            fell=bool(obs["fell"]),
            length=int(obs["episode_length"]),
            tilt=float(obs["max_tilt_rad"]),
        )
    save(
        path,
        {
            "workers": workers,
            "model_sha256": digest(MODEL),
            "norm_sha256": digest(NORM),
            "rows": rows,
        },
    )
    print(path.name, len(rows), round(time.perf_counter() - start, 1), "seconds", flush=True)
    for key in dict.fromkeys(r["method"] for r in rows):
        part = [r for r in rows if r["method"] == key]
        print(
            key,
            len(part),
            sum(r["failure"] for r in part),
            "matches" if "old_failure" in part[0] else "fell flags",
            sum(r["old_failure"] == r["failure"] and r["old_fell"] == r["fell"] for r in part)
            if "old_failure" in part[0]
            else sum(r["fell"] for r in part),
            flush=True,
        )


N = 100
CENTERS = (0.425, 0.575, 0.725, 0.925)
REGIONS = ("dy_r_low", "dz_l_high")


def match_regions(x, scores, n=10):
    # Closest face in normalized space. Both sides target the same band center.
    axes = np.abs(x).argmax(1)
    for b, c in enumerate(CENTERS):
        for name, mask in zip(
            REGIONS, ((axes == 4) & (x[:, 4] < 0), (axes == 2) & (x[:, 2] > 0)), strict=True
        ):
            candidates = np.flatnonzero(mask & (np.abs(scores - c) < 0.025))
            if len(candidates) < n:
                raise ValueError("Insufficient regional support")
            take = candidates[np.argsort(np.abs(scores[candidates] - c), kind="stable")[:n]]
            for k, j in enumerate(take):
                yield name, b * n + k, c, j, len(candidates)


def prepare():
    import diagnose_reach_hc as d
    import torch

    from indago_bigym import reach_target_dual_space
    from indago_bigym.eval_metrics import extract_failure_seeds
    from indago_lite.surrogate import FailureMLP, predict_proba

    torch.set_num_threads(1)
    with np.load(ASSETS / "training_logs.npz") as f:
        pool = np.array(
            extract_failure_seeds(
                [
                    {"config": x, "failure": y, "training_progress": z}
                    for x, y, z in zip(
                        f["configs"], f["failures"], f["training_progress"], strict=True
                    )
                ]
            )
        )
    with (DATA / "issue29/starts.csv").open() as fp:
        guesses = list(csv.DictReader(fp))[:200]
    used = []
    for j in range(20):
        rng = d.trial_rng(d.HC, j)
        for i in range(10):
            index = int(rng.integers(len(pool)))
            used.append(index)
            assert np.array_equal(pool[index], np.array(json.loads(guesses[j * 10 + i]["start"])))
            rng.random(1000)
    m = FailureMLP(input_size=6, layers=3)
    m.load_state_dict(
        torch.load(ASSETS / "surrogate_binary_f30.pt", map_location="cpu", weights_only=True)
    )
    m.eval()
    space = reach_target_dual_space()
    a = json.loads((DATA / "raw_envelope_trials.json").read_text())
    items = [
        r
        for k, v in a.items()
        if k not in ("random", "hc_safety_archive_fail")
        for t in v
        for r in t["records"]
    ]
    X = np.array([r["config"] for r in items])
    err = float(
        np.max(
            abs(
                np.array([r["predicted_failure"] for r in items])
                - predict_proba(m, space.normalize(X))
            )
        )
    )
    assert err < 1e-6
    audit = {"pool": len(pool), "used": len(used), "scores": len(items), "max_error": err}
    return m, space, pool, used, audit


def design():
    import diagnose_reach_hc as d

    from indago_lite.surrogate import predict_proba

    m, space, pool, used, audit = prepare()
    indices = np.random.default_rng(292600).choice(
        np.setdiff1d(np.arange(len(pool)), used), N, replace=False
    )
    starts = (space.normalize(pool[indices]) + 1) / 2
    evaluate = d.mlp_fn(m)
    rows = []
    costs = {}
    for method in METHODS:
        start = time.perf_counter()
        if method == "sampling":
            x = np.random.default_rng(292601).random((N, 1001, 6))
            scores = evaluate(x.reshape(-1, 6)).reshape(N, 1001)
            end = x[np.arange(N), scores.argmax(1)]
            score = scores.max(1)
        else:
            score, end, freq = d.search(evaluate, starts, method)
        costs[method] = {
            "seconds": time.perf_counter() - start,
            "scored": N * 1001,
            "gradients": 0 if method == "sampling" else 20 * N,
        }
        configs = space.low + end * (space.high - space.low)
        assert np.allclose(score, predict_proba(m, space.normalize(configs)), atol=1e-6, rtol=0)
        for i, config in enumerate(configs):
            row = {
                "method": method,
                "slot": i,
                "seed": 970000 + i,
                "config": config.tolist(),
                "score": float(score[i]),
            }
            if method != "sampling":
                row.update(
                    start_id=int(indices[i]),
                    blocked=freq[i, 0],
                    tiny=freq[i, 1],
                    stale=freq[i, 2],
                    small=freq[i, 3],
                    flat=freq[i, 4],
                )
            rows.append(row)
    x = np.random.default_rng(224).uniform(-1, 1, (100000, 6))
    scores = evaluate((x + 1) / 2)
    for key, i, c, j, support in match_regions(x, scores):
        config = space.low + ((x[j] + 1) / 2) * (space.high - space.low)
        rows.append(
            {
                "method": key,
                "slot": i,
                "seed": 971000 + i,
                "config": config.tolist(),
                "score": float(scores[j]),
                "band": c,
                "support": support,
            }
        )
    return {
        "audit": audit,
        "costs": costs,
        "platform": platform.system(),
        "sha256": {
            p.name: digest(p)
            for p in (MODEL, NORM, ASSETS / "training_logs.npz", ASSETS / "surrogate_binary_f30.pt")
        },
        "rows": rows,
    }


def experiment(out, workers):
    plan = out / "design.json"
    if not plan.exists():
        save(plan, design())
    obj = json.loads(plan.read_text())
    for name, sha in obj["sha256"].items():
        assert sha == digest(ASSETS / name)
    print(obj["audit"], len(obj["rows"]), flush=True)
    execute(obj["rows"], out / "fresh.json", workers)


def trace(out):
    """Reconstruct historical draws in physical coordinates, caching each parent gradient."""
    import diagnose_reach_hc as d

    from indago_lite.search import TorchSurrogate

    m, space, pool, _, audit = prepare()
    model = TorchSurrogate(m)
    trials = json.loads((DATA / "raw_envelope_trials.json").read_text())[d.HC]
    span = space.high - space.low
    rows = []
    for j, trial in enumerate(trials):
        rng = d.trial_rng(d.HC, j)
        for i, r in enumerate(trial["records"]):
            point = pool[rng.integers(len(pool))]
            best = point
            score = model.predict_proba(space.normalize(point))[0]
            axes = []
            blocked = flat = tiny = tied = 0
            for _ in range(20):
                g = model.saliency(space.normalize(point))
                k = int(np.argmax(abs(g)))
                axes.append(k)
                lo = point[k] if g[k] > 0 else space.low[k]
                hi = point[k] if g[k] < 0 else space.high[k]
                blocked += int((hi - lo) / span[k] <= d.EPS)
                children = np.tile(point, (50, 1))
                children[:, k] = rng.uniform(lo, hi, 50)
                tiny += int(np.count_nonzero(abs(children[:, k] - point[k]) / span[k] <= d.EPS))
                scores = model.predict_proba(space.normalize(children))
                q = scores.argmax()
                point = children[q]
                tied += int(np.count_nonzero(scores == scores[q]))
                flat += int(scores.max() == scores.min())
                if scores[q] > score:
                    score = scores[q]
                    best = point
            rows.append(
                {
                    "trial": j,
                    "slot": i,
                    "axes": axes,
                    "blocked": blocked,
                    "flat": flat,
                    "tiny": tiny,
                    "tied": tied,
                    "max_config_error": float(abs(best - r["config"]).max()),
                    "score_error": abs(float(score) - r["predicted_failure"]),
                }
            )
    stats = dict(
        audit,
        exact=sum(r["max_config_error"] == 0 for r in rows),
        single_axis=sum(len(set(r["axes"])) == 1 for r in rows),
        max_config_error=max(r["max_config_error"] for r in rows),
        max_score_error=max(r["score_error"] for r in rows),
        **{k: sum(r[k] for r in rows) for k in ("blocked", "flat", "tiny", "tied")},
    )
    print(stats)
    save(out / "trace.json", {"summary": stats, "rows": rows})


def compare(a, b):
    from scipy.stats import binomtest

    diff = np.array([x["failure"] - y["failure"] for x, y in zip(a, b, strict=True)])
    wins = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    return {
        "delta": float(diff.mean()),
        "wins": wins,
        "losses": losses,
        "exact_p": binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
    }


def diversity(labels):
    counts = np.bincount(labels, minlength=5)
    p = counts[counts > 0] / max(1, counts.sum())
    return {
        "coverage": len(p) / 5,
        "entropy": float(-(p * np.log(p)).sum() / np.log(5)),
        "counts": counts.tolist(),
    }


def summarize(part):
    from scipy.stats import binomtest

    n = len(part)
    fails = sum(r["failure"] for r in part)
    mean = float(np.mean([r["score"] for r in part]))
    return {
        "n": n,
        "failures": fails,
        "falls": sum(r["fell"] for r in part),
        "score": mean,
        "residual": fails / n - mean,
        "interval": list(binomtest(fails, n).proportion_ci(method="wilson")),
    }


def exclude_unstable(parts, checks):
    """Drop the affected pairs across search methods, leaving regional tests intact."""
    bad = set()
    for row in checks:
        if row["warnings"] and row["method"] in METHODS:
            original = parts[row["method"]][row["slot"]]
            assert original["seed"] == row["seed"] and row["match"]
            bad.add(row["seed"])
    clean = {k: [r for r in parts[k] if r["seed"] not in bad] for k in METHODS}
    return {
        "excluded_seeds": sorted(bad),
        "methods": {k: summarize(v) for k, v in clean.items()},
        "fallback-top": compare(clean["fallback"], clean["top"]),
    }


def analyze(out):
    import diagnose_reach_hc as d
    from scipy.spatial.distance import pdist
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    data = json.loads((out / "fresh.json").read_text())
    plan = json.loads((out / "design.json").read_text())
    replay = json.loads((out / "replay.json").read_text())
    for dataset in (data, replay):
        assert dataset["model_sha256"] == plan["sha256"][MODEL.name]
        assert dataset["norm_sha256"] == plan["sha256"][NORM.name]
    for obs, row in zip(data["rows"], plan["rows"], strict=True):
        assert all(obs[k] == v for k, v in row.items())
    parts = {
        k: sorted([r for r in data["rows"] if r["method"] == k], key=lambda r: r["slot"])
        for k in METHODS + REGIONS
    }
    archive = json.loads((DATA / "raw_envelope_trials.json").read_text())
    ref = np.array(
        [
            r["config"]
            for trials in archive.values()
            for t in trials
            for r in t["records"]
            if r["failure"]
        ]
    )
    with threadpool_limits(limits=1):
        km = KMeans(n_clusters=5, random_state=7, n_init=10).fit(d.BOX.normalize(ref))
    results = {"reference": len(ref), "methods": {}, "comparisons": {}, "regions": {}, "replay": {}}
    for key in OLD:
        old = [r for r in replay["rows"] if r["method"] == key]
        results["replay"][key] = [
            r["seed"] for r in old if r["failure"] != r["old_failure"] or r["fell"] != r["old_fell"]
        ]
    for key in METHODS:
        sample = parts[key]
        assert [r["seed"] for r in sample] == list(range(970000, 970000 + N))
        if key != "sampling":
            assert [r["start_id"] for r in sample] == [r["start_id"] for r in parts["top"]]
        x = d.BOX.normalize(np.array([r["config"] for r in sample]))
        dist = pdist(x[[bool(r["failure"]) for r in sample]])
        labels = np.where([r["failure"] for r in sample], km.predict(x), -1)
        blocks = []
        for group in labels.reshape(-1, 10):
            blocks.append(dict(failures=int((group >= 0).sum()), **diversity(group[group >= 0])))
        vals = summarize(sample)
        vals.update(diversity(labels[labels >= 0]))
        vals["mean_distance"] = float(dist.mean()) if len(dist) else None
        vals["blocks"] = blocks
        for metric in ("coverage", "entropy"):
            vals["mean_block_" + metric] = float(np.mean([b[metric] for b in blocks]))
        if key != "sampling":
            for metric in ("blocked", "tiny", "flat", "stale", "small"):
                vals[metric] = float(np.mean([r[metric] for r in sample]))
        results["methods"][key] = vals
        print(
            key,
            {
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in vals.items()
                if k != "blocks"
            },
        )
    for a, b in [(k, "top") for k in METHODS[1:]] + [
        ("uniform", "uniform_round"),
        ("fallback", "sampling"),
        ("fallback", "random_full"),
    ]:
        comp = compare(parts[a], parts[b])
        for metric in ("failures", "coverage", "entropy"):
            dist = np.array(
                [
                    x[metric] - y[metric]
                    for x, y in zip(
                        results["methods"][a]["blocks"],
                        results["methods"][b]["blocks"],
                        strict=True,
                    )
                ]
            )
            comp[metric + "_ci"] = d.bootstrap(dist / 10 if metric == "failures" else dist)
        results["comparisons"][a + "-" + b] = comp
        print(a, b, comp)
    for band in (*CENTERS, None):
        a, b = ([r for r in parts[k] if band is None or r["band"] == band] for k in REGIONS)
        assert [r["seed"] for r in a] == [r["seed"] for r in b]
        comp = compare(a, b)
        comp.update(
            {
                REGIONS[0]: summarize(a),
                REGIONS[1]: summarize(b),
                "max_score_gap": max(
                    abs(x["score"] - y["score"]) for x, y in zip(a, b, strict=True)
                ),
            }
        )
        results["regions"][str(band or "all")] = comp
        print(band, comp)
    path = out / "summary.json"
    if path.exists():
        print("Existing summary retained.")
    else:
        save(path, results)
    if (out / "warnings.json").exists():
        sensitive = exclude_unstable(parts, json.loads((out / "warnings.json").read_text()))
        print("Sensitivity", sensitive["excluded_seeds"], sensitive["fallback-top"])
        if not (out / "sensitivity.json").exists():
            save(out / "sensitivity.json", sensitive)
    return results


def check_chunk(rows):
    import mujoco

    from indago_bigym import reach_target_dual_space
    from indago_bigym.rl_env import (
        _WORKER_STATE,
        _init_ppo_eval_worker,
        _run_ppo_eval_chunk,
        extract_vecnorm_stats,
    )

    _init_ppo_eval_worker(
        str(MODEL), *extract_vecnorm_stats(NORM), reach_target_dual_space().to_dict(), 7000
    )
    original = mujoco.get_mju_user_warning()
    checks = []
    try:
        for r in rows:
            messages = []
            mujoco.set_mju_user_warning(messages.append)
            _, rec = _run_ppo_eval_chunk([(0, np.asarray(r["config"]), r["seed"])])[0]
            checks.append(
                {
                    "method": r["method"],
                    "slot": r["slot"],
                    "seed": r["seed"],
                    "warnings": messages,
                    "failure": int(rec["failure"]),
                    "fell": bool(rec["fell"]),
                    "mode": rec["failure_mode"],
                    "length": int(rec["episode_length"]),
                    "match": all(
                        rec[k] == r[j]
                        for k, j in (
                            ("failure", "failure"),
                            ("fell", "fell"),
                            ("episode_length", "length"),
                        )
                    ),
                }
            )
    finally:
        mujoco.set_mju_user_warning(original)
        _WORKER_STATE["env"].close()
        _WORKER_STATE.clear()
    return checks


def check_warnings(out, workers):
    import multiprocessing as mp

    data = json.loads((out / "fresh.json").read_text())
    assert data["model_sha256"] == digest(MODEL) and data["norm_sha256"] == digest(NORM)
    rows = data["rows"]
    flagged = [r for r in rows if r["fell"] or (r["failure"] and r["length"] != 700)]
    if not flagged:
        save(out / "warnings.json", [])
        return
    n = min(workers, len(flagged))
    if n == 1:
        checks = check_chunk(flagged)
    else:
        with mp.get_context("spawn").Pool(n) as pool:
            checks = [
                r
                for chunk in pool.map(check_chunk, [flagged[i::n] for i in range(n)])
                for r in chunk
            ]
    print(len(checks), sum(r["match"] for r in checks), [r for r in checks if r["warnings"]])
    save(out / "warnings.json", checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["replay", "experiment", "analyze", "trace", "warnings"])
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--run-trusted", action="store_true")
    args = p.parse_args()
    if args.action in ("experiment", "replay", "warnings") and not args.run_trusted:
        p.error("Only use --run-trusted with your own PPO and normalization files.")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.action == "replay":
        execute(fixed_rows(), out / "replay.json", args.workers)
    elif args.action == "experiment":
        experiment(out, args.workers)
    elif args.action == "trace":
        trace(out)
    elif args.action == "warnings":
        check_warnings(out, args.workers)
    else:
        analyze(out)


if __name__ == "__main__":
    main()
