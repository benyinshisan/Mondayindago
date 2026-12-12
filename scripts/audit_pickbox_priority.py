"""Recount the priority experiments from archived labels and recorded choices."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from evaluate_pickbox_priority import (
    DATA,
    ROOT,
    RULES,
    PickBoxPool,
    random_expectation,
    regions,
    replay,
    write,
)

PRIMARY = ("score", "feedback", "diverse_feedback", "weighted_diverse_feedback")
COMMON = {"sampling", "hc_saliency_fail", "hc_safety_archive_fail"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_orders(folder, out):
    rng = random.Random(2411)
    orders = [" ".join(map(str, rng.sample(range(10), 10))) for _ in range(200)]
    totals = defaultdict(Counter)
    keys = set()
    for r in read_csv(folder / "orders.csv"):
        idx = int(r["index"])
        key = (r["policy"], r["method"], idx)
        check(key not in keys and r["order"] == orders[idx], f"Order mismatch {key}")
        keys.add(key)
        if r["method"] != "random":
            totals[idx].update({name: float(r[name]) for name in ("uniform", *RULES)})
    check(len(keys) == 2200 and len(totals) == 200, "Missing sensitivity records")
    contrasts = []
    for baseline in PRIMARY[:3]:
        for name in ("uniform", *RULES):
            if name == baseline:
                continue
            delta = [counts[name] - counts[baseline] for counts in totals.values()]
            contrasts.append({
                "rule": name, "reference": baseline, "mean_difference": round(mean(delta), 4),
                "min": min(delta), "max": max(delta), "wins": sum(x > 0 for x in delta),
                "ties": delta.count(0), "losses": sum(x < 0 for x in delta),
            })
    write(out / "sensitivity.csv", contrasts)


def development(folder, out):
    for name, sha in json.loads((folder / "inputs.json").read_bytes()).items():
        check(digest(ROOT / name) == sha, f"Input changed: {name}")
    raw = {p: json.loads((DATA / f"pick_box_{p}_s2_raw_trials.json").read_bytes())
           for p in ("opus", "astra")}
    scored = {(p, m) for p in raw for m in raw[p] if m != "random"}
    check(len(scored) == 9, "Unexpected scored groups")
    counts = defaultdict(Counter)
    curves = defaultdict(Counter)
    seen = set()
    for row in read_csv(folder / "trials.csv"):
        p, m, rule = row["policy"], row["method"], row["rule"]
        budget, trial = int(row["budget"]), int(row["trial"])
        n = (budget - 20) // 8
        ids = list(map(int, row["slots"].split()))
        case = (p, m, rule, budget, trial)
        check(case not in seen and rule in RULES and budget in (44, 60, 76), str(case))
        seen.add(case)
        check(len(set(ids)) == len(ids) == (10 if trial < 2 else n), str(case))
        records = raw[p][m][trial]["records"]
        check(all(0 <= i < 10 for i in ids), "Invalid slots")
        hits = sum(records[i]["severity"] >= 2 for i in ids)
        c = counts[p, m, rule, budget]
        c.update(paid=len(ids), hits=hits)
        check(int(row["hits"]) == hits and int(row["paid"]) == c["paid"]
              and int(row["cumulative_hits"]) == c["hits"], f"Invalid tally {case}")
        if budget == 60 and (p, m) in scored:
            curves[c["paid"]][rule] += c["hits"]
    check(len(seen) == 4290, "Incomplete trial table")
    aggregated = defaultdict(Counter)
    groups = {"all": scored, "common": {(p, m) for p, m in scored if m in COMMON}}
    groups.update({p: {key for key in scored if key[0] == p} for p in raw})
    for row in read_csv(folder / "summary.csv"):
        p, m, rule = row["policy"], row["method"], row["rule"]
        budget = int(row["budget"])
        if rule != "uniform":
            c = counts.pop((p, m, rule, budget))
            check(c["hits"] == int(row["hits"]) and c["paid"] == budget, "Summary mismatch")
        for scope, pairs in groups.items():
            if (p, m) in pairs:
                aggregated[scope, rule, budget].update(
                    {k: float(row[k]) for k in ("hits", "regions_5", "regions_10", "regions_20")}
                )
    check(not counts and len(aggregated) == 4 * 14 * 3, "Incomplete summary")
    write(out / "aggregate.csv", [
        {"scope": scope, "rule": name, "per_group": b, "total_paid": b * len(groups[scope]),
         **{k: round(v, 5) for k, v in count.items()}}
        for (scope, name, b), count in aggregated.items()
    ])
    write(out / "curve.csv", [{"per_group": n, "total_paid": n * 9, **c}
                              for n, c in sorted(curves.items()) if n >= 20])
    compare_orders(folder, out)
    print("Verified development inputs, 4290 trial rows, budgets, labels and order IDs.")


def fresh(folder, out, policy=None):
    design = json.loads((folder / "design.json").read_bytes())
    files = [DATA / "pick_box_opus_s2_raw_trials.json", ROOT / "scripts/run_priority_fresh.py",
             ROOT / "docs/indago-priority-fresh.md", ROOT / "scripts/evaluate_pickbox_priority.py",
             ROOT / "src/indago_bigym/agent_eval.py", ROOT / "src/indago_bigym/wrapper.py"]
    files.extend(ROOT / "src/indago_lite" / name for name in
                 ("pickbox_priority.py", "surrogate.py", "search.py"))
    for file in files:
        check(digest(file) == design["sha256"][file.name], f"Changed input {file}")
    if policy is not None:
        check(digest(policy) == design["sha256"]["policy.py"], "Policy hash mismatch")
    old = json.loads(files[0].read_bytes())
    known = {tuple(r["config"]) for ts in old.values() for t in ts for r in t["records"]}
    configs = design["configs"]
    check(len(configs) == len(set(map(tuple, configs)) - known) == 100, "Duplicate inputs")
    check(design["sim_seed_start"] == 937100 and design["generator_seed"] == 937001,
          "Unexpected seed")
    pool = PickBoxPool(configs, design["scores"])
    rows = [json.loads((folder / f"episode-{i:02}.json").read_bytes()) for i in range(100)]
    modes = ("success", "timeout_or_miss", "drop_or_edge_collision", "fall")
    for i, row in enumerate(rows):
        s = row["severity"]
        check(row["index"] == i and row["seed"] == 937100 + i, f"Bad ID {i}")
        check(row["episode_length"] > 0 and math.isfinite(row["reward"]), f"Bad episode {i}")
        check(s in range(4) and modes[s] == row["failure_mode"] and row["fell"] == (s == 3)
              and row["protocol_success"] == (row["reward"] >= 0.25 and not row["fell"])
              and row["failure"] == (s > 0) == (not row["protocol_success"]), f"Bad label {i}")
    decisions = [json.loads((folder / f"choices-{i}.json").read_bytes()) for i in range(10)]
    check(all(set(d) == set(RULES) for d in decisions), "Missing or extra rules")
    labels = [int(row["severity"] >= 2) for row in rows]
    parts = {k: regions(pool.dist, k) for k in (5, 10, 20)}
    results = [{"rule": "uniform", "paid": 60, **random_expectation(labels, parts, 5)}]
    curve = [{"batch": i, "paid": min(i + 1, 2) * 10 + max(0, i - 1) * 5} for i in range(10)]
    for name, rule in RULES.items():
        selected = set()
        for step, chosen, _ in replay(pool, labels, rule):
            check(chosen == decisions[step][name], f"Decision mismatch {name} batch {step}")
            check(all(i // 10 == step for i in chosen), "Wrong batch")
            selected.update(chosen)
            check(len(selected) == curve[step]["paid"], "Budget violation")
            curve[step][name] = sum(labels[i] for i in selected)
        hits = {i for i in selected if labels[i]}
        results.append({"rule": name, "paid": len(selected), "hits": len(hits),
                        **{f"regions_{k}": len({ids[i] for i in hits}) for k, ids in parts.items()}})
    write(out / "fresh_summary.csv", results)
    write(out / "fresh_curve.csv", curve)
    print("Verified 100 distinct fresh episodes and all 130 batch decisions.")
    print(Counter(r["failure_mode"] for r in rows))
    for r in results:
        print(r["rule"], r["hits"], r["regions_10"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", type=Path, default=DATA / "priority")
    parser.add_argument("--fresh", type=Path, default=DATA / "priority/fresh")
    parser.add_argument("--out", type=Path, default=DATA / "priority")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    development(args.development, args.out)
    if not args.development_only:
        fresh(args.fresh, args.out, args.policy)
