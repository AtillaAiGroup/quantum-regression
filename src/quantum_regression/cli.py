"""CLI:
  quantum-regression demo [--dataset sine|interaction|radial|friedman] [--epochs 80]
  quantum-regression benchmark [--report dashboard.html]
  quantum-regression barren
"""
from __future__ import annotations

import argparse
import sys

from .data import DATASETS
from .diagnostics import barren_plateau_scan
from .pipeline import format_barren, format_dataset, run_benchmark, run_dataset
from .report import render_html


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="quantum-regression",
        description="Quantum regression: VQR + quantum kernels + "
                    "hybrid ensemble vs classical baselines (stdlib only).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="one dataset, all models")
    p_demo.add_argument("--dataset", choices=sorted(DATASETS), default="interaction")
    p_demo.add_argument("--n", type=int, default=240)
    p_demo.add_argument("--epochs", type=int, default=80)

    p_bench = sub.add_parser("benchmark", help="all datasets + diagnostics")
    p_bench.add_argument("--n", type=int, default=240)
    p_bench.add_argument("--epochs", type=int, default=80)
    p_bench.add_argument("--report", metavar="PATH", help="write HTML dashboard")

    sub.add_parser("barren", help="barren-plateau gradient-variance scan")

    args = parser.parse_args(argv)
    if args.command == "demo":
        print(format_dataset(run_dataset(args.dataset, n=args.n,
                                         epochs=args.epochs)))
        return 0
    if args.command == "benchmark":
        bench = run_benchmark(n=args.n, epochs=args.epochs)
        for res in bench["datasets"].values():
            print(format_dataset(res))
            print()
        print(format_barren(bench["barren_plateau"]))
        if args.report:
            with open(args.report, "w", encoding="utf-8") as fh:
                fh.write(render_html(bench))
            print(f"\nHTML dashboard written to {args.report}")
        return 0
    if args.command == "barren":
        print(format_barren(barren_plateau_scan()))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
