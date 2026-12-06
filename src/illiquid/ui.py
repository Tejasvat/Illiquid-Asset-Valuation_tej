"""Local web UI: a stdlib HTTP server over the valuation engine.

Serves the static terminal in ``ui/`` and a small JSON API backed by
``pipeline.value_market``.  No framework, no extra dependency — start it with
``python -m illiquid.ui`` or ``make ui``.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
from datetime import date, datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from illiquid import conventions as cv
from illiquid import evaluate, pipeline, schema
from illiquid.constants import CONFIDENCE_LEVELS

ROOT = Path(__file__).resolve().parents[2]
UI_DIR = ROOT / "ui"
AUDIT_DOC = ROOT / "docs" / "ai-audit.md"


def _audit_entries() -> list[dict]:
    """Parse docs/ai-audit.md so the UI shows the real log, not a copy of it."""
    if not AUDIT_DOC.exists():
        return []
    text = AUDIT_DOC.read_text(encoding="utf-8")
    entries = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        title = re.sub(r"^\d+\.\s*", "", head.strip())
        body = body.replace("**", "")
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        entries.append(
            {
                "title": title,
                "diagnosis": " ".join(lines[:2]),
                "status": "Resolved",
            }
        )
    return entries


def _bucket_table(bonds, centre, intervals, truth) -> list[dict]:
    lo, hi = intervals[0.90]
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    rows = []
    ratings = sorted({b.rating for b in bonds}, key=lambda r: schema.RATING_ORDINAL[r])
    for rating in ratings:
        mask = np.array([b.rating == rating for b in bonds])
        entry = {
            "rating": rating,
            "n": int(mask.sum()),
            "mean_width": float(np.mean(hi[mask] - lo[mask])),
            "bucket_quotes": 0,
        }
        if truth is not None:
            ref = np.asarray(truth, dtype=float)[mask]
            pred = np.asarray(centre, dtype=float)[mask]
            entry.update(
                {
                    "mae": float(np.mean(np.abs(pred - ref))),
                    "rmse": float(np.sqrt(np.mean((pred - ref) ** 2))),
                    "coverage": float(np.mean((ref >= lo[mask]) & (ref <= hi[mask]))),
                }
            )
        rows.append(entry)
    return rows


def build_state(data_dir: Path, seed: int = 0) -> dict:
    govt = schema.load_quotes(data_dir / "govt_quotes.csv")
    corp = schema.load_quotes(data_dir / "corp_quotes.csv")
    book = schema.load_book(data_dir / "book.csv")
    fitted = pipeline.value_market(govt, corp, book, seed=seed)

    truth_map = None
    truth_path = data_dir / "truth.csv"
    if truth_path.exists():
        truth_map = schema.load_truth(truth_path)

    centre = fitted["centre"]
    if truth_map is not None:
        truth = np.array([truth_map[b.instrument_id] for b in book])
        predictions = {b.instrument_id: float(centre[i]) for i, b in enumerate(book)}
        intervals = {
            level: (np.asarray(pair[0]), np.asarray(pair[1]))
            for level, pair in fitted["intervals"].items()
        }
        scored = evaluate.score(
            predictions,
            intervals,
            truth_map,
            groups={b.instrument_id: b.rating for b in book},
            tenor={b.instrument_id: cv.tenor_years(b.as_of, b.maturity) for b in book},
        )
    else:
        truth = None
        scored = {"accuracy": {}, "intervals": {}}

    rows = []
    for i, bond in enumerate(book):
        row = {
            "instrument_id": bond.instrument_id,
            "rating": bond.rating,
            "sector": bond.sector,
            "tenor": round(cv.tenor_years(bond.as_of, bond.maturity), 2),
            "size": round(bond.size, 1),
            "clean": round(float(centre[i]), 4),
            "lo90": round(float(fitted["intervals"][0.90][0][i]), 4),
            "hi90": round(float(fitted["intervals"][0.90][1][i]), 4),
            "spread": round(float(fitted["priced"]["spread"][i]) * 1e4, 1),
            "bucket_quotes": fitted["surface"].quote_count(bond.rating),
        }
        if truth_map is not None:
            row["truth"] = round(float(truth_map[bond.instrument_id]), 4)
            row["error"] = round(float(centre[i]) - truth_map[bond.instrument_id], 4)
        rows.append(row)

    summary = {
        "as_of": str(book[0].as_of),
        "n_book": len(book),
        "n_govt": len(govt),
        "n_corp": len(corp),
        "curve_source": fitted["curve_source"],
        "curve_params": None if fitted["curve"].params is None else [round(float(p), 6) for p in fitted["curve"].params],
        "calibration_size": int(fitted["calibrator"].n_calibration),
        "buckets_fitted": sorted(fitted["surface"].curves),
        "accuracy": scored.get("accuracy", {}),
        "intervals": scored.get("intervals", {}),
        "by_rating": _bucket_table(book, centre, fitted["intervals"], truth),
        "levels": list(CONFIDENCE_LEVELS),
    }
    return {"fitted": fitted, "summary": summary, "book": rows, "log": [], "audit": _audit_entries()}


class Handler(BaseHTTPRequestHandler):
    state: dict = {}
    server_version = "VeritasFI/1.0"

    def log_message(self, fmt, *args):  # quieter console
        return

    # -- helpers -----------------------------------------------------------
    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path) -> None:
        if not path.is_file():
            self._send({"error": "not found", "path": str(path)}, 404)
            return
        body = path.read_bytes()
        ctype, _ = mimetypes.guess_type(str(path))
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        # The pages are edited while the server runs; a cached copy would keep
        # serving a stale script and make the UI look broken.
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    # -- routes ------------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path in ("/", "/index.html"):
                self._file(UI_DIR / "index.html")
            elif path == "/api/summary":
                self._send(self.state["summary"])
            elif path == "/api/book":
                self._send({"as_of": self.state["summary"]["as_of"], "rows": self.state["book"]})
            elif path == "/api/audit":
                self._send({"entries": self.state["audit"], "log": self.state["log"]})
            elif path == "/api/health":
                self._send({"status": "ok"})
            else:
                target = (UI_DIR / path.lstrip("/")).resolve()
                if UI_DIR.resolve() not in target.parents:
                    self._send({"error": "forbidden"}, 403)
                    return
                self._file(target)
        except Exception as exc:  # pragma: no cover - defensive
            self._send({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self):
        path = self.path.split("?")[0]
        if path != "/api/valuate":
            self._send({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send({"error": "invalid JSON body"}, 400)
            return
        try:
            result = self._valuate(payload)
        except schema.SchemaError as exc:
            self._send({"error": str(exc)}, 400)
            return
        except ValueError as exc:
            self._send({"error": str(exc)}, 400)
            return
        except Exception as exc:  # pragma: no cover - defensive
            self._send({"error": f"{type(exc).__name__}: {exc}"}, 500)
            return
        self._send(result)

    def _valuate(self, payload: dict) -> dict:
        fitted = self.state["fitted"]
        as_of = date.fromisoformat(payload.get("as_of") or self.state["summary"]["as_of"])
        issue_raw = payload.get("issue_date")
        issue_date = date.fromisoformat(issue_raw) if issue_raw else as_of.replace(year=as_of.year - 5)
        bond = schema.Bond(
            instrument_id=str(payload.get("instrument_id") or "INPUT").strip(),
            as_of=as_of,
            issue_date=issue_date,
            maturity=date.fromisoformat(payload["maturity"]),
            coupon=float(payload["coupon"]) / 100.0,
            frequency=int(payload.get("frequency", 2)),
            day_count=str(payload.get("day_count", "30/360")),
            currency=str(payload.get("currency", "USD")),
            rating=str(payload["rating"]).upper(),
            sector=str(payload.get("sector", "Industrials")),
            size=float(payload.get("size", 500.0)),
        )
        if bond.maturity <= as_of:
            raise schema.SchemaError("maturity must be after the valuation date")
        if bond.rating not in schema.RATING_ORDINAL:
            raise schema.SchemaError(
                f"rating {bond.rating!r} is outside the supported scale {', '.join(schema.RATING_SCALE)}"
            )
        result = pipeline.value_instrument(bond, fitted)
        result["as_of"] = str(as_of)
        result["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        self.state["log"].insert(0, {
            "timestamp": result["timestamp"],
            "instrument_id": bond.instrument_id,
            "rating": bond.rating,
            "clean": round(result["clean"], 4),
            "lo90": round(result["intervals"]["0.90"][0], 4),
            "hi90": round(result["intervals"]["0.90"][1], 4),
            "bias": round(result["bias"], 4),
            "bucket_quotes": result["bucket_quotes"],
        })
        del self.state["log"][60:]
        return result


def serve(host: str, port: int, data_dir: Path, seed: int = 0) -> None:
    state = build_state(data_dir, seed=seed)
    Handler.state = state
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"Veritas FI  ->  http://{host}:{port}   ({state['summary']['n_book']} valuations loaded)")
    httpd.serve_forever()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--in", dest="data", default="data")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    serve(args.host, args.port, Path(args.data), seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
