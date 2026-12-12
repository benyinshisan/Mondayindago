"""Issue #29: archive diagnostics and paired search ablations (no PPO inference)."""

import argparse
import csv
import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from indago_lite.env import ConfigSpace
from indago_lite.surrogate import train_and_select

DATA = ROOT / "results/bigym2/reach_target_dual"
BOX = ConfigSpace(np.array([-0.08, -0.18, -0.18] * 2), np.array([0.18, 0.18, 0.15] * 2))
HC, RND, SAMP = "hc_saliency_fail", "hc_saliency_rnd", "sampling"
EPS = 1e-6


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def bootstrap(d):
    """Resample whole trial differences, not 200 IID observations."""
    rng = np.random.default_rng(2929)
    means = rng.choice(d, (20000, len(d))).mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def trial_rng(method, trial):
    return np.random.default_rng(100000 + 10000 * trial + zlib.crc32(method.encode()) % 10000)


def reconstruct(raw, audit):
    # Each of eight PPO workers sampled its own independent sequence. Use
    # the total training count as a conservative upper bound for each stream.
    meta = audit["binary_f0"]
    pool = np.concatenate(
        [BOX.sample(meta["n_kept"], np.random.default_rng(i)) for i in range(42, 50)]
    )
    lookup = [{v: i for i, v in enumerate(col)} for col in pool.T]
    assert all(len(t) == len(pool) for t in lookup)
    inferred, details, seed_map = {}, [], {}
    for method in [HC, RND]:
        starts = []
        for trial in raw[method]:
            rng = trial_rng(method, trial["trial"])
            for slot, row in enumerate(trial["records"]):
                end = np.array(row["config"])
                if method == HC:
                    # At least three unaltered float64 coordinates must uniquely agree.
                    key = int(rng.integers(audit["binary_f30"]["n_failure_seeds"]))
                    ids = [t[v] for t, v in zip(lookup, end) if v in t]
                    assert len(ids) >= 3 and len(set(ids)) == 1
                    assert seed_map.setdefault(key, ids[0]) == ids[0]
                    start = pool[ids[0]]
                else:
                    start = BOX.sample(1, rng)[0]
                    assert np.count_nonzero(start == end) >= 3
                starts.append(start)
                draws = rng.random((20, 50))
                distance = (1 - np.abs(BOX.normalize(end))) / 2
                j = int(distance.argmin())
                changed = int((end != start).sum())
                # A compatibility check, NOT a reconstruction of all intermediate steps:
                # march to the most extreme draw each round until end[j] is among the draws.
                value = start[j]
                compatible_round = 0
                if changed == 1 and end[j] != start[j]:
                    for step, u in enumerate(draws, 1):
                        lo, hi = (value, BOX.high[j]) if end[j] > start[j] else (BOX.low[j], value)
                        cand = lo + (hi - lo) * u
                        if end[j] in cand:
                            compatible_round = step
                            break
                        value = cand.max() if end[j] > start[j] else cand.min()
                details.append(
                    {
                        "method": method,
                        "trial": trial["trial"],
                        "slot": slot,
                        "start": json.dumps(start.tolist()),
                        "changed": changed,
                        "axis": j,
                        "margin": distance[j],
                        "compatible_round": compatible_round,
                        "score": row["predicted_failure"],
                        "failure": row["failure"],
                    }
                )
        inferred[method] = np.array(starts)
    assert len(set(seed_map.values())) == len(seed_map)
    return inferred, details


def archive(raw, details):
    stats, bins, trials, regions = {}, [], [], []
    for name, ts in raw.items():
        assert [t["trial"] for t in ts] == list(range(20))
        rows = [r for t in ts for r in t["records"]]
        end = np.array([r["config"] for r in rows])
        x = BOX.normalize(end)
        m = (1 - np.abs(x)) / 2
        assert x.shape == (200, 6) and m.min() >= 0
        y = np.array([r["failure"] for r in rows])
        p = np.array([r["predicted_failure"] for r in rows], float)
        s = stats[name] = {
            "fail": int(y.sum()),
            "n": len(y),
            "near": {str(e): int((m.min(1) <= e).sum()) for e in [0, 1e-8, 1e-7, EPS, 1e-4, 0.01]},
            "edge32": int((abs(x.astype("f")) == 1).any(1).sum()),
            "multi_edge_1pct": int(((m <= 0.01).sum(1) >= 2).sum()),
        }
        if name in (HC, RND):
            sub = [r for r in details if r["method"] == name]
            s["changed_counts"] = {str(i): sum(r["changed"] == i for r in sub) for i in range(1, 7)}
            s["one_compatible"] = sum(r["compatible_round"] > 0 for r in sub)
            s["one_fail"] = sum(r["failure"] for r in sub if r["changed"] == 1)
        if name == "random":
            continue
        s.update(
            mean=float(p.mean()), min=float(p.min()), max=float(p.max()), gap=float((p - y).mean())
        )
        if name in (HC, RND, SAMP):
            # Assign each point to the nearest face, in units of the axis range.
            axis = m.argmin(1)
            for j, col in enumerate(("dx_l", "dy_l", "dz_l", "dx_r", "dy_r", "dz_r")):
                for side in (-1, 1):
                    ix = (axis == j) & (np.sign(x[:, j]) == side)
                    if ix.any():
                        regions.append(
                            {
                                "method": name,
                                "axis": col,
                                "side": side,
                                "n": ix.sum(),
                                "fail": y[ix].sum(),
                                "mean_score": p[ix].mean(),
                                "rate": y[ix].mean(),
                                "gap": (p[ix] - y[ix]).mean(),
                            }
                        )
        for j, (a, b) in enumerate(zip(p.reshape(20, 10), y.reshape(20, 10))):
            trials.append({"method": name, "trial": j, "mean_score": a.mean(), "failures": b.sum()})
        for i in range(10):
            ix = np.minimum((p * 10).astype(int), 9) == i
            if ix.any():
                bins.append(
                    {
                        "method": name,
                        "lower": i / 10,
                        "n": ix.sum(),
                        "fail": y[ix].sum(),
                        "mean_score": p[ix].mean(),
                        "rate": y[ix].mean(),
                    }
                )

    def vectors(name):
        r = [t for t in trials if t["method"] == name]
        return np.array([[t["mean_score"], t["failures"] / 10] for t in r]).T

    dp, dy = vectors(SAMP) - vectors(HC)
    stats["sampling_minus_hc"] = {
        key: {"mean": float(v.mean()), "ci95": bootstrap(v)}
        for key, v in [("observed", dy), ("predicted", dp), ("residual", dy - dp)]
    }
    lo = max(stats[SAMP]["min"], stats[HC]["min"])
    hi = min(stats[SAMP]["max"], stats[HC]["max"])
    stats["overlap"] = {"range": [lo, hi]}
    for k in [HC, SAMP]:
        kept = [r for t in raw[k] for r in t["records"] if lo <= r["predicted_failure"] <= hi]
        stats["overlap"][k] = [sum(r["failure"] for r in kept), len(kept)]
    return stats, bins, trials, regions


class Slice:
    """Bilinear interpolation over the archived symmetric x,z slice. Inputs in [0,1]."""

    def __init__(self):
        with np.load(DATA / "spatial_heatmap_data.npz") as z:
            self.grid = z["grid_p_fail"].T.astype(float)
            assert self.grid.shape == (41, 41)
            for j, key in [(0, "xs"), (2, "zs")]:
                np.testing.assert_allclose(z[key], np.linspace(BOX.low[j], BOX.high[j], 41))

    def __call__(self, x, grad=False):
        pos = x * 40
        ij = np.minimum(pos.astype(int), 39)
        i, j = ij.T
        u, v = (pos - ij).T
        a, b, c, d = (
            self.grid[i, j],
            self.grid[i + 1, j],
            self.grid[i, j + 1],
            self.grid[i + 1, j + 1],
        )
        if grad:
            return 40 * np.column_stack(
                ((b - a) * (1 - v) + (d - c) * v, (c - a) * (1 - u) + (d - b) * u)
            )
        return ((1 - u) * a + u * b) * (1 - v) + ((1 - u) * c + u * d) * v


def mlp_fn(model):
    model.eval()

    def evaluate(x, grad=False):
        with torch.set_grad_enabled(grad):
            xt = torch.tensor(2 * x - 1, dtype=torch.float32, requires_grad=grad)
            val = model(xt).softmax(1)[:, 1]
            if grad:
                return 2 * torch.autograd.grad(val.sum(), xt)[0].numpy()
            return val.numpy()

    return evaluate


def audit_slice(surface):
    """Use the 81 stored projected gradients and exact grid scores, no fitted model."""
    with np.load(DATA / "spatial_heatmap_data.npz") as f:
        xy = f["quiver"][:, :2]
        grad = f["quiver"][:, 2:]
    raw = (xy - BOX.low[[0, 2]]) / (BOX.high - BOX.low)[[0, 2]]
    grid = np.rint(raw * 40).astype(int)
    np.testing.assert_allclose(raw, grid / 40, atol=1e-12)
    best = abs(grad).argmax(1)
    approx = surface(grid / 40, True)
    agreement = (abs(approx).argmax(1) == best) & (
        np.sign(grad[np.arange(len(best)), best]) == np.sign(approx[np.arange(len(best)), best])
    )
    rows = []
    for pt, g, j, same in zip(grid, grad, best, agreement, strict=True):
        base = surface.grid[tuple(pt)]

        def line(axis, pt=pt, g=g):
            direction = int(np.sign(g[axis]))
            values = (
                range(pt[axis] + direction, 41 if direction > 0 else -1, direction)
                if direction
                else range(41)
            )
            return [
                surface.grid[tuple(np.where(np.arange(2) == axis, v, pt))]
                for v in values
                if v != pt[axis]
            ]

        primary, other = line(j), line(1 - j)
        rows.append(
            {
                "x_index": pt[0],
                "z_index": pt[1],
                "top_axis": "xz"[j],
                "direction_agrees": int(same),
                "top_blocked": int(not primary),
                "alternative_open": int(bool(other)),
                "score": base,
                "alternate_gain": max([base, *other]) - base,
            }
        )
    return rows


def search(evaluate, start, rule, eps=EPS):
    """20 batches of 50 as in HillClimbingGenerator, one gradient per parent."""
    n, dim = start.shape
    x = start.copy()
    best = x.copy()
    score = evaluate(x)
    rng = np.random.default_rng(292901)
    batch = np.arange(n)[:, None]
    counts = np.zeros((n, 5))
    for _ in range(20):
        g = evaluate(x, True)
        mag = abs(g)
        top = mag.argmax(1)
        # A zero gradient in repository code resamples the entire coordinate.
        room = np.where(g > 0, 1 - x, np.where(g < 0, x, 1.0))
        blocked = room[batch[:, 0], top] <= eps
        eligible = np.where(room > eps, mag, -1.0)
        if rule == "fallback":
            top = np.where(blocked & (eligible.max(1) >= 0), eligible.argmax(1), top)
        # Common random numbers for coordinate assignment and step lengths.
        u = rng.random((n, 50))
        steps = rng.random((n, 50))
        if rule.endswith("_round"):
            u = np.broadcast_to(u[:, :1], u.shape)
        if rule.startswith("weighted"):
            total = mag.sum(1, keepdims=True)
            cdf = np.cumsum(
                np.divide(mag, total, out=np.full_like(mag, 1.0 / dim), where=total > 0), 1
            )
            idx = (u[:, :, None] > cdf[:, None, :-1]).sum(2)
        elif rule in ("uniform", "uniform_round", "random_full"):
            idx = (u * dim).astype(int)
        else:
            idx = np.broadcast_to(top[:, None], (n, 50))
        values = x[batch, idx]
        sign = g[batch, idx] if rule != "random_full" else np.zeros_like(values)
        lo = np.where(sign > 0, values, 0.0)
        hi = np.where(sign < 0, values, 1.0)
        children = np.broadcast_to(x[:, None, :], (n, 50, dim)).copy()
        children[batch, np.arange(50), idx] = lo + (hi - lo) * steps
        scores = evaluate(children.reshape(-1, dim)).reshape(n, 50)
        winner = np.argmax(scores, axis=1)
        counts[:, 0] += blocked
        counts[:, 1] += (hi - lo <= eps).mean(1)
        counts[:, 2] += scores.max(1) <= score
        counts[:, 3] += (np.abs(children[batch, np.arange(50), idx] - values) <= EPS).mean(1)
        counts[:, 4] += scores.max(1) == scores.min(1)
        x = children[np.arange(n), winner]
        update = scores.max(1) > score
        best[update] = x[update]
        score = np.maximum(score, scores.max(1))
    return score, best, counts / 20


def experiment(label, evaluate, starts):
    rows = []
    for rule in (
        "top",
        "exact",
        "fallback_1e-8",
        "fallback",
        "fallback_1e-4",
        "weighted_round",
        "weighted",
        "uniform_round",
        "uniform",
        "random_full",
    ):
        cutoffs = {"exact": 0.0, "fallback_1e-8": 1e-8, "fallback_1e-4": 1e-4}
        score, end, freq = search(
            evaluate, starts, "fallback" if rule in cutoffs else rule, eps=cutoffs.get(rule, EPS)
        )
        if rule == "top":
            baseline = score
        for i, s in enumerate(score):
            rows.append(
                {
                    "surface": label,
                    "rule": rule,
                    "start_id": i,
                    "score": s,
                    "delta": s - baseline[i],
                    "blocked_top": freq[i, 0],
                    "tiny_proposals": freq[i, 1],
                    "stale": freq[i, 2],
                    "small_step": freq[i, 3],
                    "flat_batch": freq[i, 4],
                    "changed": (abs(end[i] - starts[i]) > EPS).sum(),
                    "end": json.dumps(end[i].tolist()),
                }
            )
    return rows


def summarize(rows):
    result = []
    for label, rule in dict.fromkeys((r["surface"], r["rule"]) for r in rows):
        sub = [r for r in rows if r["surface"] == label and r["rule"] == rule]
        means = {
            k: np.mean([r[k] for r in sub])
            for k in [
                "score",
                "delta",
                "blocked_top",
                "tiny_proposals",
                "stale",
                "small_step",
                "flat_batch",
                "changed",
            ]
        }
        pts = np.array([json.loads(r["end"]) for r in sub])
        result.append(
            dict(
                surface=label,
                rule=rule,
                **means,
                wins=sum(r["delta"] > 1e-6 for r in sub),
                losses=sum(r["delta"] < -1e-6 for r in sub),
                unique_3dp=len(np.unique(pts.round(3), axis=0)),
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA / "issue29")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw = json.loads((DATA / "raw_envelope_trials.json").read_text())
    audit = json.loads((DATA / "surrogate_drift_audit.json").read_text())
    starts, details = reconstruct(raw, audit)
    stats, bins, trials, regions = archive(raw, details)
    stats["sha256"] = {
        f: hashlib.sha256((DATA / f).read_bytes()).hexdigest()
        for f in [
            "raw_envelope_trials.json",
            "surrogate_drift_audit.json",
            "spatial_heatmap_data.npz",
        ]
    }
    stats["versions"] = {"numpy": np.__version__, "torch": torch.__version__}
    write_table(out / "starts.csv", details)
    write_table(out / "score_bins.csv", bins)
    write_table(out / "regions.csv", regions)
    write_table(out / "trials.csv", trials)
    surface = Slice()
    write_table(out / "slice_check.csv", audit_slice(surface))
    rows = experiment("slice", surface, np.random.default_rng(292900).random((200, 2)))
    training = [r for t in raw["random"] for r in t["records"]]
    stats["replacement_models"] = []
    for seed in range(3):
        model, info = train_and_select(
            training, BOX, filter_percent=0.0, layer_options=(2,), seeds=(seed,)
        )
        stats["replacement_models"].append({"seed": seed, "test": info["test"]})
        rows += experiment(f"mlp{seed}", mlp_fn(model), (BOX.normalize(starts[HC]) + 1) / 2)
    write_table(out / "ablation.csv", summarize(rows))
    write_table(out / "runs.csv", rows)
    (out / "archive.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
