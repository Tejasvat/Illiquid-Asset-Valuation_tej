"""Command-line interface: one-command valuation run and a benchmark harness."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from illiquid import pipeline, schema
from illiquid.constants import CONFIDENCE_LEVELS
from illiquid.curve import fit_curve
from illiquid.credit import fit_spread_surface
from illiquid import engine, report as rp


def _resolve(input_dir: Path, explicit: dict[str, str | None]) -> dict[str, Path]:
    files = {
        "govt_quotes": explicit.get("govt") or input_dir / "govt_quotes.csv",
        "corp_quotes": explicit.get("corp") or input_dir / "corp_quotes.csv",
        "book": explicit.get("book") or input_dir / "book.csv",
    }
    truth = explicit.get("truth")
    if truth:
        files["truth"] = Path(truth)
    elif (input_dir / "truth.csv").exists():
        files["truth"] = input_dir / "truth.csv"
    resolved = {k: Path(v) for k, v in files.items()}
    for key, path in resolved.items():
        if not path.exists():
            raise SystemExit(f"input not found: {key} -> {path}")
    return resolved


def _summary_lines(payload: dict) -> list[str]:
    lines = [
        "",
        f"as of              : {payload['as_of']}",
        f"government quotes  : {payload['n_govt_quotes']}  (curve: {payload['curve_source']})",
        f"corporate quotes   : {payload['n_corp_quotes']}",
        f"book size          : {payload['n_book']}",
        f"rating buckets fit : {', '.join(payload['rating_buckets_fitted'])}",
        f"calibration points : {payload['calibration_size']}",
        "",
    ]
    metrics = payload.get("metrics")
    if metrics:
        acc = metrics["accuracy"]
        lines += [
            "out-of-sample accuracy (price points per 100 notional)",
            f"  MAE {acc['mae']:.4f}   RMSE {acc['rmse']:.4f}   bias {acc['bias']:+.4f}   "
            f"p95 |err| {acc['p95_abs_error']:.4f}   max |err| {acc['max_abs_error']:.4f}",
            "",
            "conformal intervals",
        ]
        for level, stats in metrics["intervals"].items():
            lines.append(
                f"  {float(level) * 100:4.0f}%  coverage {stats['coverage']:.3f}   "
                f"mean width {stats['mean_width']:.4f}   p95 width {stats['p95_width']:.4f}"
            )
        conditional = metrics.get("conditional", {}).get("0.90")
        if conditional:
            lines += ["", "90% coverage by rating bucket"]
            for bucket, stats in sorted(conditional.items()):
                lines.append(
                    f"  {bucket:4s} n={stats['n']:4d}  coverage {stats['coverage']:.3f}  "
                    f"mean width {stats['mean_width']:.4f}"
                )
        bucket_lines = metrics.get("buckets_fitted")
        if bucket_lines is not None:
            lines += ["", f"rating buckets with an own spread curve: {bucket_lines}"]
    return lines


def cmd_run(args) -> int:
    files = _resolve(Path(args.input), {"govt": args.govt, "corp": args.corp,
                                        "book": args.book, "truth": args.truth})
    request = {k: str(v) for k, v in files.items()}
    request["seed"] = args.seed
    started = time.perf_counter()
    payload = pipeline.price_portfolio(request)
    payload["runtime_seconds"] = round(time.perf_counter() - started, 3)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = payload["valuations"][:10]
    print(rp.console_table(rows, ["instrument_id", "rating", "tenor", "clean_price", "lo90", "hi90"]))
    print("\n".join(_summary_lines(payload)))
    print(f"\nreport written to {out_dir / 'report.json'}  "
          f"({payload['runtime_seconds']}s, {len(payload['valuations'])} valuations)")
    return 0


def cmd_bench(args) -> int:
    data = Path(args.input)
    govt = schema.load_quotes(data / "govt_quotes.csv")
    corp = schema.load_quotes(data / "corp_quotes.csv")
    book = schema.load_book(data / "book.csv")
    truth_frame = schema.load_truth(data / "truth.csv")
    truth = np.array([truth_frame[b.instrument_id] for b in book])

    maes, biases, coverages, widths = [], [], {level: [] for level in CONFIDENCE_LEVELS}, {level: [] for level in CONFIDENCE_LEVELS}
    conditional: dict[str, list[float]] = {}
    groups = [b.rating for b in book]
    for seed in range(args.markets):
        result = pipeline.value_market(govt, corp, book, seed=seed)
        centre = np.asarray(result["centre"], dtype=float)
        errors = centre - truth
        maes.append(float(np.mean(np.abs(errors))))
        biases.append(float(np.mean(errors)))
        for level, (lo, hi) in result["intervals"].items():
            lo = np.asarray(lo, dtype=float)
            hi = np.asarray(hi, dtype=float)
            coverages[level].append(float(np.mean((truth >= lo) & (truth <= hi))))
            widths[level].append(float(np.mean(hi - lo)))
            if level == 0.90:
                for rating in sorted(set(groups)):
                    mask = np.array([g == rating for g in groups])
                    conditional.setdefault(rating, []).append(
                        float(np.mean((truth[mask] >= lo[mask]) & (truth[mask] <= hi[mask])))
                    )

    large_path = data / "book_large.csv"
    latency = {}
    if large_path.exists():
        large = schema.load_book(large_path)
        curve = fit_curve(govt)
        surface = fit_spread_surface(corp, curve)
        timings = []
        for _ in range(7):
            started = time.perf_counter()
            engine.price_book(large, curve, surface)
            timings.append((time.perf_counter() - started) * 1e3)
        arr = np.array(timings)
        latency = {
            "book_size": len(large),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "runs": len(timings),
        }

    payload = {
        "markets": args.markets,
        "book_size": len(book),
        "n_govt_quotes": len(govt),
        "n_corp_quotes": len(corp),
        "mae": {"median": float(np.median(maes)), "iqr": float(np.percentile(maes, 75) - np.percentile(maes, 25))},
        "bias": {"median": float(np.median(biases))},
        "coverage": {f"{lvl:.2f}": {"median": float(np.median(coverage))} for lvl, coverage in coverages.items()},
        "mean_width": {f"{lvl:.2f}": float(np.median(w)) for lvl, w in widths.items()},
        "conditional_90": {r: float(np.median(v)) for r, v in sorted(conditional.items())},
        "latency": latency,
        "interval_levels": list(CONFIDENCE_LEVELS),
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="illiquid", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="value a book of illiquid bonds")
    run.add_argument("--in", dest="input", default="data")
    run.add_argument("--out", default="out")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--govt")
    run.add_argument("--corp")
    run.add_argument("--book")
    run.add_argument("--truth")
    run.set_defaults(func=cmd_run)

    bench = sub.add_parser("bench", help="latency and calibration benchmark")
    bench.add_argument("--in", dest="input", default="data")
    bench.add_argument("--out", default="out")
    bench.add_argument("--markets", type=int, default=5)
    bench.set_defaults(func=cmd_bench)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
