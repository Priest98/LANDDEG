"""Command line: `landdeg synth` and `landdeg run`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pipeline import run
from .synthetic import make_survey


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="landdeg", description="Land degradation hazard assessment from soil data.")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synth", help="write a synthetic demo survey")
    s.add_argument("--n", type=int, default=60, help="number of samples (default 60)")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", default="data/synthetic_samples.csv")

    r = sub.add_parser("run", help="score a survey and write the report")
    r.add_argument("--input", required=True, help="CSV or Excel file of samples")
    r.add_argument("--method", default="config/method.toml", help="TOML method file")
    r.add_argument("--out", default="outputs", help="output folder")
    r.add_argument(
        "--weights",
        choices=["config", "pca"],
        default="config",
        help="use weights from the method file, or derive them by PCA",
    )
    r.add_argument("--boundary", help="optional boundary file (GeoJSON/Shapefile/GPKG) to clip and draw")
    r.add_argument("--group", default="land_use", help="column to compare groups by (default land_use)")

    args = parser.parse_args(argv)

    if args.command == "synth":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        make_survey(args.n, args.seed).to_csv(out, index=False)
        print(f"wrote {args.n} synthetic samples to {out}")
        return 0

    try:
        res = run(args.input, args.method, args.out, args.weights, args.boundary, args.group)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    dist = res.table["degradation_class"].value_counts(normalize=True).mul(100).round(1)
    print(f"scored {len(res.table)} samples -> {res.report_path}")
    for cls, pct in dist.items():
        if pct:
            print(f"  {cls}: {pct}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
