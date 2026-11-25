"""Command-line entry point for the Indago-lite experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiment import (
    aggregate_results,
    load_config,
    prepare_agent_and_surrogate,
    run_all,
    run_search_matrix,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Indago-lite: surrogate-guided DRL testing")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Run the full experiment")
    run_parser.add_argument("--config", type=Path, default=Path("experiments/configs/cartpole.yaml"))
    run_parser.add_argument("--out", type=Path, default=Path("results/cartpole"))
    run_parser.add_argument("--force", action="store_true", help="Ignore cached artefacts")

    prep_parser = sub.add_parser("prepare", help="Only train agent, dataset and surrogate")
    prep_parser.add_argument("--config", type=Path, default=Path("experiments/configs/cartpole.yaml"))
    prep_parser.add_argument("--out", type=Path, default=Path("results/cartpole"))
    prep_parser.add_argument("--force", action="store_true")

    search_parser = sub.add_parser("search", help="Only run the search matrix (requires prepare)")
    search_parser.add_argument("--config", type=Path, default=Path("experiments/configs/cartpole.yaml"))
    search_parser.add_argument("--out", type=Path, default=Path("results/cartpole"))
    search_parser.add_argument("--force", action="store_true")

    analyze_parser = sub.add_parser("analyze", help="Aggregate an existing trial file")
    analyze_parser.add_argument("--out", type=Path, default=Path("results/cartpole"))

    plot_parser = sub.add_parser("plot", help="Generate figures from summary.json")
    plot_parser.add_argument("--out", type=Path, default=Path("results/cartpole"))

    budget_parser = sub.add_parser("budget", help="Run the search-budget sweep")
    budget_parser.add_argument("--config", type=Path, default=Path("experiments/configs/cartpole.yaml"))
    budget_parser.add_argument("--out", type=Path, default=Path("results/cartpole"))
    budget_parser.add_argument("--budgets", type=int, nargs="+", default=None)

    args = parser.parse_args()
    if args.command == "run":
        result = run_all(args.config, args.out, force=args.force)
        print(json.dumps({k: v for k, v in result.items() if k in ("surrogate", "agent", "progress")}, indent=2))
    elif args.command == "prepare":
        cfg = load_config(args.config)
        artifacts, model, info, progress, _final = prepare_agent_and_surrogate(cfg, args.out, force=args.force)
        print(json.dumps({"agent": artifacts.metadata, "surrogate": info}, indent=2))
    elif args.command == "search":
        cfg = load_config(args.config)
        artifacts, model, info, progress, _final = prepare_agent_and_surrogate(cfg, args.out, force=False)
        raw = run_search_matrix(cfg, args.out, artifacts, model, progress, force=args.force)
        result = aggregate_results(raw, args.out)
        print(json.dumps(result["summary"], indent=2))
    elif args.command == "analyze":
        raw_path = args.out / "raw" / "trials.json"
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        result = aggregate_results(raw, args.out)
        print(json.dumps(result["summary"], indent=2))
    elif args.command == "plot":
        from .plots import make_all_figures

        make_all_figures(args.out)
        print(f"Figures written to {args.out / 'figures'}")
    elif args.command == "budget":
        from .budget import plot_budget_sweep, run_budget_sweep

        payload = run_budget_sweep(args.config, args.out, budgets=args.budgets)
        plot_budget_sweep(args.out)
        print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
