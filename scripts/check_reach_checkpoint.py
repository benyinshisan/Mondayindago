"""Replay 10 archived PPO inputs after recovery. Never train or alter the source archive."""

import argparse
import json
import sys
from pathlib import Path

from collect_reach_checkpoint import DEFAULT_DEST, MODEL, STEPS, sha256

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/bigym2/reach_target_dual"


def plan():
    archive = json.loads((RESULTS / "raw_envelope_trials.json").read_text(encoding="utf-8"))
    trial = archive["random"][0]
    if trial["trial"] != 0 or len(trial["records"]) != 10:
        raise ValueError("Unexpected Phase 2 random trial")
    return [
        {
            "seed": 620000 + index,
            "config": row["config"],
            "expected_failure": row["failure"],
            "expected_fell": row["fell"],
        }
        for index, row in enumerate(trial["records"])
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--out", type=Path, default=RESULTS / "cache/recovery-smoke.json")
    parser.add_argument("--run-trusted", action="store_true", help="Load trusted PPO and pickle")
    args = parser.parse_args()
    rows = plan()
    if not args.run_trusted:
        print(json.dumps({"plan_only": True, "cases": rows}, indent=2))
        return
    model = args.source / MODEL
    norm = args.source / f"vecnorm_{STEPS}.pkl"
    for file in (model, norm):
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(file)
    if args.out.exists():
        raise FileExistsError(f"Choose another --out path: {args.out}")

    import numpy as np

    sys.path.insert(0, str(ROOT / "src"))
    from indago_bigym import evaluate_ppo_configs, reach_target_dual_space

    observed = evaluate_ppo_configs(
        model,
        norm,
        reach_target_dual_space("envelope"),
        np.asarray([r["config"] for r in rows], dtype=np.float64),
        seeds=[r["seed"] for r in rows],
        episode_length=7000,
        n_workers=1,
    )
    for row, rec in zip(rows, observed, strict=True):
        row["failure"] = int(rec["failure"])
        row["fell"] = bool(rec["fell"])
        row["match"] = (
            row["failure"] == row["expected_failure"] and row["fell"] == row["expected_fell"]
        )
    report = {
        "model_sha256": sha256(model),
        "vecnorm_sha256": sha256(norm),
        "matches": sum(r["match"] for r in rows),
        "cases": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
    print(f"Matched {report['matches']}/{len(rows)} archived outcomes. Report: {args.out}")
    if report["matches"] != len(rows):
        raise SystemExit("Check the mismatches before starting new experiments.")


if __name__ == "__main__":
    main()
