"""
compare_runs.py  -  cross-model quality verification

Compares two or more genre-finder run folders (each holding one JSON per
track) and reports where the models agree and disagree. Use it every time
you try a new model/provider to decide whether its results are trustworthy.

Usage:
    python compare_runs.py "C:\\\\Music\\\\Analysis\\classified" "C:\\\\Music\\\\Analysis\\lmstudio_run"
    python compare_runs.py runA runB runC --csv comparison.csv

The FIRST folder is treated as the reference (your best-quality run).
Output: per-track table + agreement percentages + a CSV if requested.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def load_run(folder: Path) -> dict[str, dict]:
    """Map source_file -> result dict for every completed analysis JSON."""
    out = {}
    for fp in sorted(folder.glob("*.json")):
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("genre"):  # only completed syntheses
            key = d.get("source_file") or fp.stem
            out[key] = d
    return out


def model_label(d: dict) -> str:
    llm = d.get("llm") or {}
    return llm.get("model", "unknown")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="Compare genre-finder runs across models.")
    ap.add_argument("runs", nargs="+", help="Two or more run folders (first = reference)")
    ap.add_argument("--csv", default=None, help="Also write the comparison table to this CSV")
    args = ap.parse_args()

    if len(args.runs) < 2:
        print("Need at least two run folders.", file=sys.stderr)
        sys.exit(1)

    folders = [Path(r) for r in args.runs]
    runs = [load_run(f) for f in folders]
    names = [f.name for f in folders]

    ref = runs[0]
    if not ref:
        print(f"No completed analyses found in reference folder {folders[0]}", file=sys.stderr)
        sys.exit(1)

    # Which model produced each run (from the first record that names one).
    for name, run in zip(names, runs):
        models = {model_label(d) for d in run.values()}
        print(f"run '{name}': {len(run)} tracks, model(s): {', '.join(sorted(models))}")
    print()

    header = ["track", f"{names[0]} (ref)"] + names[1:] + ["bucket_match", "confidence_ref"]
    rows = []
    stats = {n: {"same_bucket": 0, "compared": 0} for n in names[1:]}

    for key in sorted(ref):
        r = ref[key]
        ref_bucket = (r.get("genre") or {}).get("bucket", "?")
        ref_primary = (r.get("genre") or {}).get("primary", "?")
        row = [r.get("title") or key, f"{ref_bucket} / {ref_primary}"]
        matches = []
        for n, run in zip(names[1:], runs[1:]):
            o = run.get(key)
            if not o:
                row.append("(missing)")
                matches.append("-")
                continue
            b = (o.get("genre") or {}).get("bucket", "?")
            p = (o.get("genre") or {}).get("primary", "?")
            row.append(f"{b} / {p}")
            stats[n]["compared"] += 1
            if b == ref_bucket:
                stats[n]["same_bucket"] += 1
                matches.append("SAME")
            else:
                matches.append("DIFF")
        row.append(" ".join(matches))
        row.append((r.get("genre") or {}).get("confidence", ""))
        rows.append(row)

    # Print table (trimmed widths for the console).
    widths = [28, 34] + [34] * (len(names) - 1) + [12, 6]
    print("  ".join(h[:w].ljust(w) for h, w in zip(header, widths)))
    for row in rows:
        print("  ".join(str(c)[:w].ljust(w) for c, w in zip(row, widths)))

    print()
    for n, s in stats.items():
        if s["compared"]:
            pct = 100 * s["same_bucket"] / s["compared"]
            print(f"bucket agreement — {n} vs {names[0]}: {s['same_bucket']}/{s['compared']} ({pct:.0f}%)")
            if pct >= 75:
                print("   -> acceptable; review the DIFF rows before trusting fine-grained fields")
            else:
                print("   -> LOW; this model likely isn't reliable for this task")
        else:
            print(f"bucket agreement — {n}: no overlapping tracks with reference")

    # Human-review list: any model disagreement, or shaky reference confidence.
    review = []
    for row in rows:
        conf = row[-1]
        low_conf = isinstance(conf, (int, float)) and conf < 0.6
        if "DIFF" in row[-2] or low_conf:
            review.append(row[0])
    if review:
        print(f"\nTracks needing a human ear ({len(review)}) — models disagree or confidence < 0.6:")
        for t in review:
            print(f"  - {t}")
        print("These are the rows to walk through with the artist on the verification sheet;")
        print("everything else is consensus and can be trusted as-is.")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
