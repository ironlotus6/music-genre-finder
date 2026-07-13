"""
consensus.py  -  v0.4  multi-model consensus merger

Takes two or more genre-finder run folders and produces a CONSENSUS run:
for each track, the genre bucket is decided by majority vote across models,
and every track is labeled unanimous / majority / disputed. The full record
(mood, pitch, comps, ...) is taken from the highest-priority run that agrees
with the winning bucket — so field quality follows your best model while
the genre call gets the robustness of the ensemble.

Usage:
    python consensus.py "C:\\\\Music\\\\Analysis\\classified" "C:\\\\Music\\\\Analysis\\chain_run" "C:\\\\Music\\\\Analysis\\lmstudio_run" --out "C:\\\\Music\\\\Analysis\\consensus"

Folder order = priority order (put your most trusted run first).
Outputs: one JSON per track + _consensus.csv + a printed review list.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


def load_run(folder: Path) -> dict[str, dict]:
    out = {}
    for fp in sorted(folder.glob("*.json")):
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("genre"):
            out[d.get("source_file") or fp.stem] = d
    return out


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="Merge runs into a majority-vote consensus.")
    ap.add_argument("runs", nargs="+", help="Run folders, most trusted first")
    ap.add_argument("--out", "-o", default="consensus", help="Output folder")
    args = ap.parse_args()

    folders = [Path(r) for r in args.runs]
    runs = [load_run(f) for f in folders]
    names = [f.name for f in folders]
    if sum(bool(r) for r in runs) < 2:
        print("Need at least two non-empty runs.", file=sys.stderr)
        sys.exit(1)

    all_keys = sorted({k for r in runs for k in r})
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    review = []
    for key in all_keys:
        present = [(n, r[key]) for n, r in zip(names, runs) if key in r]
        if len(present) < 2:
            continue  # can't vote with one opinion
        votes = Counter((d.get("genre") or {}).get("bucket", "?") for _, d in present)
        bucket, top_count = votes.most_common(1)[0]
        n = len(present)
        if top_count == n:
            level = "unanimous"
        elif top_count > n / 2:
            level = "majority"
        else:
            level = "disputed"
            # No majority: fall back to the highest-priority run's bucket.
            bucket = (present[0][1].get("genre") or {}).get("bucket", "?")

        # Base record: highest-priority run that voted for the winning bucket.
        base_name, base = next(((nm, d) for nm, d in present
                                if (d.get("genre") or {}).get("bucket") == bucket),
                               present[0])
        record = dict(base)
        record["consensus"] = {
            "bucket": bucket,
            "level": level,
            "votes": dict(votes),
            "runs_counted": n,
            "fields_from": base_name,
            "needs_human_review": level != "unanimous",
        }
        title = record.get("title") or key
        if level != "unanimous":
            review.append((title, level, dict(votes)))

        out_file = out_dir / f"{Path(key).stem}.json"
        out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        g = record.get("genre") or {}
        rows.append([title, bucket, g.get("primary", ""), level, top_count, n,
                     base_name, "; ".join(f"{k}:{v}" for k, v in votes.items())])

    csv_path = out_dir / "_consensus.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["title", "consensus_bucket", "primary", "level",
                    "votes_for_winner", "runs_counted", "fields_from", "all_votes"])
        w.writerows(rows)

    unan = sum(1 for r in rows if r[3] == "unanimous")
    maj = sum(1 for r in rows if r[3] == "majority")
    disp = sum(1 for r in rows if r[3] == "disputed")
    print(f"\n{len(rows)} tracks merged from {len(names)} runs -> {out_dir}")
    print(f"  unanimous: {unan}   majority: {maj}   disputed: {disp}")
    print(f"  CSV: {csv_path}")
    if review:
        print(f"\nFor the artist's ear ({len(review)}):")
        for title, level, votes in review:
            print(f"  - {title}  [{level}]  " + ", ".join(f"{k} x{v}" for k, v in votes.items()))


if __name__ == "__main__":
    main()
