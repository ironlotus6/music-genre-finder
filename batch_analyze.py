"""
batch_analyze.py  -  v0.3  batch processor for the audio-engineer-grade schema

Walks a folder of audio files and produces:
  - one JSON per track in the output directory
  - one _summary.csv with the flattened key fields across all tracks
  - one _failures.txt if anything errored

Usage:
    python batch_analyze.py "C:\\\\Music\\\\Songs"
    python batch_analyze.py "C:\\\\Music\\\\Songs" --docs "C:\\\\Music\\\\Documents" --out "C:\\\\Music\\\\Analysis"
    python batch_analyze.py "C:\\\\Music\\\\Songs" --features-only   # skip LLM, free/offline
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from genre_finder import analyze

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus"}


def find_audio_files(folder: Path, recursive: bool) -> list[Path]:
    walker = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in walker if p.is_file() and p.suffix.lower() in AUDIO_EXTS)


def _join(xs: list | None) -> str:
    return " / ".join(str(x) for x in (xs or []))


def write_summary_csv(results: list[dict], out_dir: Path) -> Path:
    csv_path = out_dir / "_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            # identifiers
            "file", "title",
            # genre (dual)
            "bucket_genre", "curator_genre", "secondary_genres", "confidence",
            # mood / energy / instrumentation
            "mood", "energy_level",
            "vocal_or_instrumental", "lead_instruments", "supporting_instruments", "vocal_style",
            "production_character",
            # audio engineering (LLM synthesis)
            "streaming_readiness", "compression_character", "clipping_risk",
            "tonal_balance", "stereo_character", "mix_notes",
            # audio engineering (objective numbers from librosa)
            "bpm", "key", "integrated_lufs", "sample_peak_dbfs", "true_peak_dbfs", "crest_factor_db",
            "rms", "spectral_centroid_hz", "onset_rate_per_sec",
            "hp_ratio", "lr_correlation", "side_energy_ratio",
            # band energy
            "band_sub_bass", "band_bass", "band_low_mids", "band_mids",
            "band_high_mids", "band_presence", "band_brilliance",
            # prompt & lyrics
            "stated_style_tags", "stated_instruments", "prompt_alignment",
            "has_lyrics", "lyrics_language", "lyrics_themes", "lyrics_topics",
            "narrative_arc", "explicit",
            # curator output
            "about", "curator_pitch", "best_playlist_buckets", "comp_artists",
            "tags", "duration_sec",
        ])
        for r in results:
            g = r.get("genre") or {}
            m = (r.get("audio_features") or {}).get("musical") or {}
            l = (r.get("audio_features") or {}).get("loudness") or {}
            s = (r.get("audio_features") or {}).get("spectral") or {}
            rh = (r.get("audio_features") or {}).get("rhythmic") or {}
            st = (r.get("audio_features") or {}).get("stereo") or {}
            bands = s.get("band_energy_ratios") or {}
            inst = r.get("instrumentation") or {}
            ae = r.get("audio_engineering") or {}
            pa = r.get("prompt_analysis") or {}
            la = r.get("lyrics_analysis") or {}
            af = r.get("audio_features") or {}

            w.writerow([
                r.get("source_file", ""),
                r.get("title", ""),
                g.get("bucket", ""), g.get("primary", ""),
                _join(g.get("secondary")), g.get("confidence", ""),
                _join(r.get("mood")), r.get("energy_level", ""),
                inst.get("type", ""), _join(inst.get("lead_instruments")),
                _join(inst.get("supporting_instruments")), inst.get("vocal_style", ""),
                _join(r.get("production_character")),
                ae.get("streaming_readiness", ""), ae.get("compression_character", ""),
                ae.get("clipping_risk", ""), ae.get("tonal_balance", ""),
                ae.get("stereo_character", ""), ae.get("mix_notes", ""),
                m.get("bpm", ""), m.get("key", ""),
                l.get("integrated_lufs", ""), l.get("sample_peak_dbfs", ""), l.get("true_peak_dbfs", ""),
                l.get("crest_factor_db", ""), l.get("rms", ""),
                s.get("centroid_hz", ""), rh.get("onset_rate_per_sec", ""),
                rh.get("harmonic_to_percussive_ratio", ""),
                st.get("lr_correlation", ""), st.get("side_energy_ratio", ""),
                bands.get("sub_bass", ""), bands.get("bass", ""),
                bands.get("low_mids", ""), bands.get("mids", ""),
                bands.get("high_mids", ""), bands.get("presence", ""),
                bands.get("brilliance", ""),
                _join(pa.get("stated_style_tags")), _join(pa.get("stated_instruments")),
                pa.get("achieved_style_alignment", ""),
                la.get("has_lyrics", r.get("has_lyrics", "")), la.get("language", ""),
                _join(la.get("themes")), _join(la.get("topics")),
                la.get("narrative_arc", ""), la.get("explicit_content", ""),
                r.get("about", ""), r.get("curator_pitch", ""),
                _join(r.get("best_playlist_buckets")), _join(r.get("comp_artists")),
                _join(r.get("tags")), af.get("duration_sec", ""),
            ])
    return csv_path


def main() -> None:
    # Force UTF-8 stdout/stderr so Unicode filenames (e.g. 夜中) don't crash
    # Windows Python's default cp1252 encoding.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="Batch audio-engineer-grade analysis for a folder of tracks.")
    ap.add_argument("folder", help="Folder containing audio files (e.g. C:\\\\Music\\\\Songs)")
    ap.add_argument("--docs", "-d", help="Documents folder with docx sidecars", default=None)
    ap.add_argument("--out", "-o", default="Analysis", help="Output directory")
    ap.add_argument("--recursive", "-r", action="store_true", help="Walk subdirectories")
    ap.add_argument("--features-only", action="store_true", help="Skip LLM (free, offline)")
    ap.add_argument("--model", default="claude-opus-4-8",
                    help="Model name (Anthropic, or the provider's model name with --base-url)")
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible endpoint (Ollama/Groq/Gemini/OpenRouter) — see llm_providers.py")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip tracks that already have a JSON in the output dir (resume a stopped batch)")
    ap.add_argument("--no-think", action="store_true",
                    help="Ask reasoning models (Qwen3 etc.) to skip the thinking block — much faster")
    ap.add_argument("--providers", default=None, metavar="JSON_FILE",
                    help="Failover chain config (see providers.example.json)")
    args = ap.parse_args()

    providers = None
    if args.providers:
        import json as _json
        providers = _json.loads(Path(args.providers).read_text(encoding="utf-8-sig"))

    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"ERROR: {folder} is not a directory.", file=sys.stderr)
        sys.exit(1)

    # Auto-discover Documents folder if not specified.
    if not args.docs:
        guess = folder.parent / "Documents"
        if guess.is_dir():
            args.docs = str(guess)
            print(f"(auto-discovered docs: {guess})")

    audio_files = find_audio_files(folder, args.recursive)
    if not audio_files:
        print(f"No audio files found in {folder}.")
        sys.exit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(audio_files)} audio file(s) in {folder}.")
    print(f"Output dir: {out_dir.resolve()}")
    if args.features_only:
        print("Mode: features-only (no LLM, no API cost)")
    print()

    results: list[dict] = []
    failures: list[tuple[str, str]] = []
    start = time.time()

    for i, audio in enumerate(audio_files, 1):
        print(f"\n=== [{i}/{len(audio_files)}] {audio.name} ===")
        existing = out_dir / f"{audio.stem}.json"
        if args.skip_existing and existing.exists():
            try:
                import json as _json
                prior = _json.loads(existing.read_text(encoding="utf-8"))
                if prior.get("genre"):  # only skip if synthesis actually completed
                    print("   skipped (already analyzed)")
                    results.append(prior)
                    continue
            except Exception:
                pass  # unreadable/partial file -> redo it
        try:
            result = analyze(str(audio), args.docs, str(out_dir), args.features_only,
                             model=args.model, base_url=args.base_url,
                             no_think=args.no_think, providers=providers)
            results.append(result)
            g = result.get("genre") or {}
            if g:
                print(f"   -> {g.get('bucket', '?')} / {g.get('primary', '?')}  (conf={g.get('confidence', '?')})")
        except Exception as e:
            print(f"   FAILED: {e}")
            failures.append((audio.name, str(e)))

    elapsed = time.time() - start

    if results:
        csv_path = write_summary_csv(results, out_dir)
        print(f"\nSummary CSV: {csv_path}")

    if failures:
        fail_path = out_dir / "_failures.txt"
        fail_path.write_text("\n".join(f"{n}\t{e}" for n, e in failures), encoding="utf-8")
        print(f"{len(failures)} failure(s) logged to: {fail_path}")

    print(f"\nDone in {elapsed:.1f}s. {len(results)} ok, {len(failures)} failed, of {len(audio_files)} total.")


if __name__ == "__main__":
    main()
