"""Reproduce docs/indago-priority-protocol.md with Python 3.11+ (standard library)."""

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from indago_lite.pickbox_priority import PickBoxPool, Rule  # noqa: E402

DATA = ROOT / "results" / "bigym2" / "pick_box"
RULES = {name: Rule(name) for name in ("first", "score", "reverse", "farthest", "centroid")}
for weighted in (False, True):
    for diverse in (False, True):
        for feedback in (False, True):
            name = ("weighted_" if weighted else "") + ("diverse_" if diverse else "")
            name += "feedback" if feedback else "static"
            RULES[name] = Rule(weighted=weighted, diverse=diverse, feedback=feedback)


def load(trials, scored):
    trials = sorted(trials, key=lambda t: t["trial"])
    if [t["trial"] for t in trials] != list(range(10)) or any(
        len(t["records"]) != 10 for t in trials
    ):
        raise ValueError("Expected 10 trials of 10 candidates")
    rows = [r for t in trials for r in t["records"]]
    configs = [tuple(r["config"]) for r in rows]
    if len(set(configs)) != 100:
        raise ValueError("Duplicate configurations within group")
    scores, labels = [], []
    for r in rows:
        s = r["severity"]
        if (r["predicted_failure"] is not None) != scored:
            raise ValueError("Unexpected score availability")
        if (s not in range(4) or bool(r["failure"]) != (s > 0)
                or (s == 2) != (r["failure_mode"] == "drop_or_edge_collision")
                or (scored and s not in (1, 2))):
            raise ValueError("Unexpected failure taxonomy")
        scores.append(r["predicted_failure"] if scored else 0.0)
        labels.append(int(s >= 2))
    return PickBoxPool(configs, scores), labels


def regions(dist, k):
    """Retrospective evaluation only. Region IDs never enter candidate selection."""
    centers = [0]
    while len(centers) < k:
        centers.append(max(range(len(dist)), key=lambda i: min(dist[i][j] for j in centers)))
    return [min(centers, key=row.__getitem__) for row in dist]


def replay(pool, labels, rule, count=5, order=range(10)):
    observed, tested = {}, []
    for step, trial in enumerate(order):
        batch = list(range(trial * 10, trial * 10 + 10))
        chosen = batch if step < 2 else pool.select(batch, count, observed, tested, rule)
        # No label from the current batch can affect selection within the batch.
        tested.extend(chosen)
        outcomes = {i: labels[i] for i in chosen}
        if step < 2 or rule.feedback:
            observed.update(outcomes)
        yield trial, chosen, sum(outcomes.values())


def random_expectation(labels, partitions, count):
    """Uniform draws without replacement within each batch, after warm-up."""
    expected = sum(labels[:20]) + sum(labels[20:]) * count / 10
    coverage = {}
    for k, ids in partitions.items():
        total = 0.0
        for region in set(ids):
            miss = 1.0
            for start in range(0, 100, 10):
                n = sum(labels[i] for i in range(start, start + 10) if ids[i] == region)
                draws = 10 if start < 20 else count
                miss *= math.comb(10 - n, draws) / math.comb(10, draws)
            total += 1 - miss
        coverage[f"regions_{k}"] = round(total, 6)
    return {"hits": expected, **coverage}


def check_previous(old, policy, method, name, rows):
    for trial, chosen, hits in rows:
        reference = old[policy, method, trial]
        if name in reference and hits != int(reference[name]):
            raise ValueError(f"Baseline drift: {policy} {method} {trial} {name}")
        key = name + "_slots"
        if key in reference and reference[key] != slots(chosen):
            raise ValueError(f"Selection drift: {policy} {method} {trial} {name}")


def slots(chosen):
    return " ".join(str(i % 10) for i in chosen)


def write(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main(out):
    old_path = DATA / "severity_replay" / "trials.csv"
    with old_path.open(encoding="utf-8") as stream:
        old = {(r["policy"], r["method"], int(r["trial"])): r for r in csv.DictReader(stream)}
    rng = random.Random(2411)
    orders = [rng.sample(range(10), 10) for _ in range(200)]
    inputs = [old_path, ROOT / "src/indago_lite/pickbox_priority.py", Path(__file__),
              ROOT / "docs/indago-priority-protocol.md"]
    groups = {}
    for policy in ("astra", "opus"):
        path = DATA / f"pick_box_{policy}_s2_raw_trials.json"
        inputs.append(path)
        for method, trials in json.loads(path.read_text(encoding="utf-8")).items():
            groups[policy, method] = load(trials, method != "random")
    if len(groups) != 11 or len(old) != 90:
        raise ValueError("Expected nine scored groups and two supplementary groups")
    for (policy, method), (pool, labels) in groups.items():
        if method != "random":
            for name in ("score", "first", "reverse", "static", "feedback"):
                check_previous(old, policy, method, name, replay(pool, labels, RULES[name]))
    print("Reproduced 90 baseline batches, including score and feedback slots.", flush=True)

    summaries, details, shuffled = [], [], []
    for (policy, method), (pool, labels) in groups.items():
        group = {"policy": policy, "method": method}
        partitions = {k: regions(pool.dist, k) for k in (5, 10, 20)}
        for count in (3, 5, 7):
            budget = 20 + count * 8
            summaries.append({**group, "rule": "uniform", "budget": budget,
                              **random_expectation(labels, partitions, count)})
            for name, rule in RULES.items():
                picks, hits = [], 0
                for trial, chosen, n in replay(pool, labels, rule, count):
                    picks.extend(chosen)
                    hits += n
                    details.append({**group, "rule": name, "budget": budget, "trial": trial,
                                    "slots": slots(chosen), "hits": n,
                                    "paid": len(picks), "cumulative_hits": hits})
                if len(set(picks)) != budget:
                    raise ValueError("Unequal test budgets")
                summaries.append({
                    **group, "rule": name, "budget": budget, "hits": hits,
                    **{f"regions_{k}": len({ids[i] for i in picks if labels[i]})
                       for k, ids in partitions.items()},
                })
        for index, order in enumerate(orders):
            totals = {name: sum(h for _, _, h in replay(pool, labels, rule, order=order))
                      for name, rule in RULES.items()}
            warm = sum(labels[t * 10 + i] for t in order[:2] for i in range(10))
            shuffled.append({**group, "index": index, "order": " ".join(map(str, order)),
                             "uniform": (sum(labels) + warm) / 2, **totals})
        print(f"Completed {policy}/{method}", flush=True)
    out.mkdir(exist_ok=True, parents=True)
    write(out / "summary.csv", summaries)
    write(out / "trials.csv", details)
    write(out / "orders.csv", shuffled)
    hashes = {p.resolve().relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in inputs}
    (out / "inputs.json").write_bytes((json.dumps(hashes, indent=2) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DATA / "priority")
    main(parser.parse_args().out)
