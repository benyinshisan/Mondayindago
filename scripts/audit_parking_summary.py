"""Check the archived Parking aggregation without claiming a raw-log rerun.

Author: 陈博文 2260031814.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

SCOPE = (
    "Arithmetic audit of the archived per-seed aggregate. Original VM logs and "
    "clustering inputs were not available locally; this is not a fresh "
    "official-environment execution."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/official_parking/summary.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/pong_behaviour/parking-summary-audit.json"),
    )
    args = parser.parse_args()
    normalized_bytes = args.summary.read_bytes().replace(b"\r\n", b"\n")
    data = json.loads(normalized_bytes.decode("utf-8"))
    rows = []
    for row in data["methods"]:
        counts = row["per_seed_failures"]
        assert len(counts) == 10 and all(isinstance(x, int) and 0 <= x <= 10 for x in counts)
        assert sum(counts) == row["failures"]
        assert abs(statistics.mean(counts) - row["failure_mean"]) < 1e-10
        assert abs(statistics.stdev(counts) - row["failure_std"]) < 1e-10
        assert abs(row["failure_rate"] - sum(counts) / 100) < 1e-10
        rows.append(
            {
                "method": row["method"],
                "failures": sum(counts),
                "configurations": 100,
                "mean": statistics.mean(counts),
                "sample_sd": statistics.stdev(counts),
            }
        )
    report = {
        "author": "陈博文 2260031814",
        "date": "2026-12-06",
        "summary_sha256": hashlib.sha256(normalized_bytes).hexdigest(),
        "scope": SCOPE,
        "rows": rows,
        "passed": True,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
