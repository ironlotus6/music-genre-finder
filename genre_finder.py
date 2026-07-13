"""
genre_finder.py  -  v0.3  audio-engineer-grade

Analyzes an audio track (Suno-generated or otherwise) plus its Suno prompt
and lyrics, and produces a JSON report aimed at playlist-curator outreach
and library organization.

Written from an audio-engineer's perspective. Emits streaming-readiness
metrics (LUFS), true peak, dynamic range, band energy distribution, stereo
character, and a dual-format genre — a DistroKid-compliant "bucket" field
for submission plus a curator-language "primary" field for pitching.

Auto-discovers a simple project layout: audio in a `Songs/` folder,
`{title} - Prompt and Lyrics.docx` / `{title} - Prompt.docx` and optional
`{title} - Prior Submitted Genres.docx` in a `Documents/` folder.

Usage:
    $env:ANTHROPIC_API_KEY = "sk-ant-..."
    python genre_finder.py "C:\\\\Music\\\\Songs\\Meadows.wav"
    python genre_finder.py "C:\\\\Music\\\\Songs\\Meadows.wav" --docs "C:\\\\Music\\\\Documents"
    python genre_finder.py "C:\\\\Music\\\\Songs\\Meadows.wav" --out C:\\\\Music\\\\Analysis
    python genre_finder.py "C:\\\\Music\\\\Songs\\Meadows.wav" --features-only  # skip LLM call
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import librosa
import numpy as np
from anthropic import Anthropic

try:
    import pyloudnorm as pyln
    _HAS_PYLN = True
except ImportError:
    _HAS_PYLN = False

try:
    import docx as _docx  # python-docx
    _HAS_DOCX = True
except ImportError:
    _HAS_DOCX = False


# ============================ constants ============================

# DistroKid's exact genre list (DistroKid's published genre list).
# The LLM is required to pick the `genre.bucket` value from THIS list only.
DISTROKID_GENRES = [
    "Afrobeat", "Afropop", "Alternative", "Big Band", "Blues",
    "Children's Music", "Christian/Gospel", "Classical", "Comedy",
    "Contemporary Latin", "Country", "Dance", "Electronic",
    "Fitness & Workout", "Folk", "French Pop", "German Folk",
    "German Pop", "Hip Hop/Rap", "Holiday", "J-Pop", "Jazz", "K-Pop",
    "Latin", "Latin House", "Latin Jazz", "Latin Urban", "Maskandi",
    "Metal", "New Age", "Pop", "Pop in Spanish", "Punk", "R&B/Soul",
    "Reggae", "Rock", "Rock en Español", "Singer/Songwriter",
    "Soundtrack", "Spoken Word", "Vocal", "World", "Xigaza",
]

# Krumhansl-Schmuckler key profiles.
MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)
PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Frequency bands for tonal-balance analysis (Hz).
FREQ_BANDS = [
    ("sub_bass",   20,    60),
    ("bass",       60,    250),
    ("low_mids",   250,   500),
    ("mids",       500,   2000),
    ("high_mids",  2000,  4000),
    ("presence",   4000,  6000),
    ("brilliance", 6000,  20000),
]


# ============================ metadata loading ============================


def _slugify(name: str) -> str:
    """Normalise a title for matching sidecar filenames."""
    # Strip anything that looks like a mastering annotation.
    s = re.sub(r"\s*-\s*(48kHz|44kHz|48KHz|24-bit|MASTER|RELEASE|PRO REMASTER|COPY|HD|REMASTER HD|RELEASE COPY 2?|2026-\d{2}-\d{2}).*$", "", name, flags=re.IGNORECASE)
    return s.strip()


def _read_docx(path: Path) -> str:
    """Extract text from a .docx file, preserving paragraph structure."""
    if not _HAS_DOCX:
        raise RuntimeError("python-docx not installed. Run: pip install python-docx")
    d = _docx.Document(str(path))
    return "\n".join(p.text for p in d.paragraphs if p.text.strip())


def _parse_prompt_lyrics(text: str) -> tuple[str, str]:
    """Split a Prompt-and-Lyrics doc into (prompt, lyrics)."""
    # Normalise
    text = text.replace("\r\n", "\n").strip()
    prompt = ""
    lyrics = ""
    # Simple state machine over lines.
    current = None
    prompt_lines: list[str] = []
    lyrics_lines: list[str] = []
    for line in text.split("\n"):
        low = line.strip().lower()
        if low.startswith("prompt:"):
            current = "prompt"
            after = line.split(":", 1)[1].strip()
            if after:
                prompt_lines.append(after)
            continue
        if low.startswith("lyrics:"):
            current = "lyrics"
            after = line.split(":", 1)[1].strip()
            if after:
                lyrics_lines.append(after)
            continue
        if current == "prompt":
            prompt_lines.append(line)
        elif current == "lyrics":
            lyrics_lines.append(line)
    return "\n".join(prompt_lines).strip(), "\n".join(lyrics_lines).strip()


def _parse_prior_genres(text: str) -> list[dict]:
    """Parse a Prior Submitted Genres doc into structured genre-with-confidence."""
    out: list[dict] = []
    source = None
    for line in text.replace("\r\n", "\n").split("\n"):
        line = line.strip()
        if not line:
            continue
        # Section headers like "SubmitHub AI:"
        if line.endswith(":") and "%" not in line:
            source = line.rstrip(":").strip()
            continue
        # Lines like "Adult Contemporary (29%)"
        m = re.match(r"(.+?)\s*\((\d+)%\)\s*$", line)
        if m and source:
            out.append({
                "source": source,
                "genre": m.group(1).strip(),
                "confidence_pct": int(m.group(2)),
            })
    return out


def load_sidecar(audio_path: Path, docs_dir: Path | None) -> dict:
    """Auto-discover prompt / lyrics / prior-genres docs alongside the audio."""
    if docs_dir is None or not docs_dir.is_dir():
        return {}
    stem = _slugify(audio_path.stem)
    out: dict = {"title": stem}

    # Try exact title matches with common suffixes.
    candidates = list(docs_dir.iterdir())

    def _find(suffix_words: list[str]) -> Path | None:
        for c in candidates:
            if not c.is_file() or c.suffix.lower() != ".docx":
                continue
            cname = c.stem.lower()
            if cname.startswith(stem.lower()[:min(len(stem), 20)]) and all(w in cname for w in suffix_words):
                return c
        return None

    # Prompt (and lyrics).
    pl = _find(["prompt", "lyrics"]) or _find(["prompt"])
    if pl:
        try:
            text = _read_docx(pl)
            prompt, lyrics = _parse_prompt_lyrics(text)
            if prompt:
                out["suno_prompt"] = prompt
            if lyrics:
                out["lyrics"] = lyrics
        except Exception as e:
            out["_sidecar_error"] = f"failed to read {pl.name}: {e}"

    # Prior genres.
    pg = _find(["prior", "submitted", "genres"])
    if pg:
        try:
            text = _read_docx(pg)
            priors = _parse_prior_genres(text)
            if priors:
                out["prior_submitted_genres"] = priors
        except Exception:
            pass

    # Multilingual lyrics (e.g. multilingual releases with per-language lyric files).
    multi = {}
    for c in candidates:
        if not c.is_file() or c.suffix.lower() != ".docx":
            continue
        cname = c.stem
        if cname.startswith(stem[:min(len(stem), 20)]) and "lyrics" in cname.lower() and "-" in cname:
            # Try to pull the language marker off the end.
            parts = [p.strip() for p in cname.split("-")]
            lang = parts[-1] if parts else "unknown"
            try:
                multi[lang] = _read_docx(c)
            except Exception:
                pass
    if len(multi) > 1:
        out["lyrics_by_language"] = multi
        # Prefer English as the primary lyrics field if we didn't already have it.
        if "lyrics" not in out and "English" in multi:
            out["lyrics"] = multi["English"]

    return out


# ============================ audio features ============================


def estimate_key(y: np.ndarray, sr: int) -> str:
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    best_key, best_score, best_mode = 0, -np.inf, "major"
    for i in range(12):
        maj = np.corrcoef(chroma, np.roll(MAJOR_PROFILE, i))[0, 1]
        minr = np.corrcoef(chroma, np.roll(MINOR_PROFILE, i))[0, 1]
        if maj > best_score:
            best_key, best_score, best_mode = i, maj, "major"
        if minr > best_score:
            best_key, best_score, best_mode = i, minr, "minor"
    return f"{PITCH_CLASSES[best_key]} {best_mode}"


def _true_peak_dbtp(y: np.ndarray, sr: int, oversample: int = 4) -> float:
    """Inter-sample (true) peak in dBTP via polyphase oversampling.

    Streaming services measure true peak, not sample peak — inter-sample
    peaks on a reconstructed waveform can exceed the largest sample value
    by ~0.5-1 dB, which changes the clipping-risk verdict.
    """
    from scipy.signal import resample_poly
    if y.ndim == 1:
        y = y[np.newaxis, :]
    peak = 0.0
    for ch in y:
        up = resample_poly(ch, oversample, 1)
        peak = max(peak, float(np.max(np.abs(up))))
    return float(20 * np.log10(peak + 1e-10))


def _band_energy_ratios(y_mono: np.ndarray, sr: int) -> dict:
    """Fraction of spectral ENERGY (power, not magnitude) in each of the
    7 named frequency bands. Uses |STFT|^2 so ratios reflect actual energy
    distribution rather than being skewed toward quiet bands."""
    stft = np.abs(librosa.stft(y_mono)) ** 2
    freqs = librosa.fft_frequencies(sr=sr)
    band_energy = stft.sum(axis=1)  # sum across time
    total = float(band_energy.sum()) + 1e-10
    out = {}
    for name, lo, hi in FREQ_BANDS:
        mask = (freqs >= lo) & (freqs < min(hi, sr / 2))
        out[name] = round(float(band_energy[mask].sum() / total), 4) if mask.any() else 0.0
    return out


def _tonal_balance_label(bands: dict) -> str:
    """One-word summary of where the mix's energy lives."""
    low = bands.get("sub_bass", 0) + bands.get("bass", 0)
    mid = bands.get("low_mids", 0) + bands.get("mids", 0)
    high = bands.get("high_mids", 0) + bands.get("presence", 0) + bands.get("brilliance", 0)
    top = max(low, mid, high)
    if top == low and low > mid + 0.05:
        return "bass-heavy"
    if top == high and high > mid + 0.05:
        return "bright"
    if top == mid:
        return "mid-forward"
    return "balanced"


ANALYSIS_SR = 22050  # rate for tempo/key/onset/HPSS — plenty for musical features


def extract_audio_features(audio_path: str) -> dict:
    """Extract objective audio descriptors — audio-engineer grade.

    Loudness, peak, band-energy, and stereo metrics run at the file's
    NATIVE rate (they describe the master). Tempo/key/onsets/HPSS run at
    a downsampled ANALYSIS_SR — musically identical results, and it keeps
    runtime sane on high-rate masters (48kHz today, 384k/1536k tomorrow).
    """
    # Load at native sample rate, keep stereo when available.
    y_stereo, sr = librosa.load(audio_path, sr=None, mono=False)
    if y_stereo.ndim == 1:
        y_mono = y_stereo
        is_stereo = False
    else:
        y_mono = librosa.to_mono(y_stereo)
        is_stereo = True

    duration = float(librosa.get_duration(y=y_mono, sr=sr))

    # Downsampled copy for the musically-oriented features.
    if sr > ANALYSIS_SR:
        y_an = librosa.resample(y_mono, orig_sr=sr, target_sr=ANALYSIS_SR)
        sr_an = ANALYSIS_SR
    else:
        y_an, sr_an = y_mono, sr

    # --- Musical ---
    tempo_raw, _ = librosa.beat.beat_track(y=y_an, sr=sr_an)
    tempo_arr = np.atleast_1d(tempo_raw)
    bpm = float(tempo_arr[0]) if tempo_arr.size > 0 else 0.0
    key = estimate_key(y_an, sr_an)

    # --- Loudness / dynamics (native rate — these describe the master) ---
    rms = float(librosa.feature.rms(y=y_mono).mean())
    sample_peak = float(np.max(np.abs(y_mono)) + 1e-10)
    sample_peak_dbfs = float(20 * np.log10(sample_peak))
    try:
        true_peak_dbfs = _true_peak_dbtp(y_stereo if is_stereo else y_mono, sr)
    except Exception:
        true_peak_dbfs = sample_peak_dbfs  # fall back to sample peak
    crest_db = float(20 * np.log10(sample_peak / (rms + 1e-10)))

    integrated_lufs = None
    if _HAS_PYLN:
        try:
            meter = pyln.Meter(sr)
            audio_for_lufs = y_stereo.T if is_stereo else y_mono
            integrated_lufs = float(meter.integrated_loudness(audio_for_lufs))
        except Exception:
            integrated_lufs = None

    # --- Spectral (native rate — band split reaches to 20 kHz) ---
    centroid = float(librosa.feature.spectral_centroid(y=y_mono, sr=sr).mean())
    rolloff = float(librosa.feature.spectral_rolloff(y=y_mono, sr=sr).mean())
    zcr = float(librosa.feature.zero_crossing_rate(y_mono).mean())
    bands = _band_energy_ratios(y_mono, sr)

    # --- Rhythmic (analysis rate) ---
    onsets = librosa.onset.onset_detect(y=y_an, sr=sr_an)
    onset_rate = float(len(onsets) / duration) if duration > 0 else 0.0
    y_h, y_p = librosa.effects.hpss(y_an)
    hp_ratio = float(np.sum(y_h ** 2) / (np.sum(y_p ** 2) + 1e-10))

    # --- Stereo ---
    lr_corr = None
    side_ratio = None
    if is_stereo and y_stereo.shape[0] == 2:
        l, r = y_stereo[0], y_stereo[1]
        if l.std() > 0 and r.std() > 0:
            lr_corr = float(np.corrcoef(l, r)[0, 1])
        mid = (l + r) / 2
        side = (l - r) / 2
        mid_e = float(np.sum(mid ** 2))
        side_e = float(np.sum(side ** 2))
        side_ratio = float(side_e / (mid_e + side_e + 1e-10))

    # --- Convenience buckets for the LLM ---
    energy_bucket = "low" if rms < 0.05 else ("medium" if rms < 0.12 else "high")
    tonal_label = _tonal_balance_label(bands)

    return {
        "duration_sec": round(duration, 2),
        "sample_rate": int(sr),
        "channels": 2 if is_stereo else 1,
        "musical": {
            "bpm": round(bpm, 1),
            "key": key,
        },
        "loudness": {
            "rms": round(rms, 4),
            "energy_bucket": energy_bucket,
            "integrated_lufs": round(integrated_lufs, 2) if integrated_lufs is not None else None,
            "sample_peak_dbfs": round(sample_peak_dbfs, 2),
            "true_peak_dbfs": round(true_peak_dbfs, 2),  # oversampled inter-sample peak (dBTP)
            "crest_factor_db": round(crest_db, 2),
        },
        "spectral": {
            "centroid_hz": round(centroid, 1),
            "rolloff_hz": round(rolloff, 1),
            "zero_crossing_rate": round(zcr, 4),
            "band_energy_ratios": bands,
            "tonal_balance_label": tonal_label,
        },
        "rhythmic": {
            "onset_rate_per_sec": round(onset_rate, 2),
            "harmonic_to_percussive_ratio": round(hp_ratio, 2),
        },
        "stereo": {
            "is_stereo": is_stereo,
            "lr_correlation": round(lr_corr, 3) if lr_corr is not None else None,
            "side_energy_ratio": round(side_ratio, 3) if side_ratio is not None else None,
        },
    }


# ============================ LLM synthesis ============================

SYSTEM_INSTRUCTIONS = """\
You are a music analyst and audio engineer producing structured metadata
for an independent musician who uses AI music generation
(Suno) and then masters his own work. The metadata you produce serves two
purposes: (1) digital-distribution submission via DistroKid/Slaps.com, and
(2) direct outreach to playlist curators. Speak in playlist-curator
language, not Discogs micro-genres. Be honest about uncertainty.\
"""


def _distrokid_bucket_rules() -> str:
    return (
        "The `genre.bucket` field MUST be one of exactly these DistroKid "
        "categories (case-sensitive, pick the single best fit): "
        + ", ".join(f'"{g}"' for g in DISTROKID_GENRES)
        + "."
    )


def build_user_prompt(features: dict, metadata: dict) -> str:
    parts = ["AUDIO FEATURES (objective measurements — treat as ground truth):", json.dumps(features, indent=2)]

    if metadata.get("title"):
        parts.append(f"\nTITLE: {metadata['title']}")

    if metadata.get("suno_prompt"):
        parts.append(f"\nSUNO PROMPT (what the artist asked Suno to make):\n{metadata['suno_prompt']}")

    if metadata.get("lyrics"):
        parts.append(f"\nLYRICS (English or primary language):\n{metadata['lyrics']}")

    if metadata.get("lyrics_by_language"):
        parts.append("\nLYRICS ALSO AVAILABLE IN LANGUAGES: " + ", ".join(metadata["lyrics_by_language"].keys()))

    if metadata.get("prior_submitted_genres"):
        parts.append("\nPRIOR GENRE ANALYSIS from third-party AI (use as calibration signal — agree if the audio supports it, disagree if it doesn't):")
        for p in metadata["prior_submitted_genres"]:
            parts.append(f"  - [{p['source']}] {p['genre']} ({p['confidence_pct']}%)")

    parts.append("""
TASK
Return exactly one JSON object (no prose, no code fences). The schema is
below. Every field is required. Follow the RULES strictly.

{
  "genre": {
    "bucket": "...",                   // MUST be one of the DistroKid categories, see rules
    "primary": "...",                  // detailed curator-language sub-genre inside the bucket (e.g. "synthpop", "dark pop", "chillhop", "indie folk")
    "secondary": ["...", "..."],       // 1-3 additional curator-language tags
    "confidence": 0.0                  // 0..1
  },
  "mood": ["..."],                     // 2-4 mood descriptors
  "energy_level": "low|medium|high",
  "instrumentation": {
    "type": "vocal|instrumental|mostly_instrumental",
    "lead_instruments": ["..."],
    "supporting_instruments": ["..."],
    "vocal_style": ""                  // "" if instrumental
  },
  "production_character": ["..."],     // 1-3 descriptors (lo-fi, polished, vintage analog, etc.)

  "lyrics_analysis": {
    "has_lyrics": true,                // false if instrumental — everything below is empty in that case
    "language": "",                    // e.g. "English", "Japanese", "Multilingual (English/Japanese)"
    "themes": ["...", "..."],          // 2-4 abstract themes (nostalgia, longing, defiance, community)
    "topics": ["...", "..."],          // 2-4 concrete topics (a night drive, an old friend, sports, drinking)
    "narrative_arc": "",               // 1 sentence describing the arc if any
    "literary_devices": ["..."],       // 0-3 devices actually present (metaphor, refrain, wordplay, dialect)
    "explicit_content": false,
    "notes": ""                        // 1 sentence flagging anything unusual (e.g. use of Boontling, invented language, non-linear structure)
  },

  "prompt_analysis": {
    "stated_style_tags": ["..."],      // pull the style words directly from the Suno prompt
    "stated_instruments": ["..."],     // pull instruments named in the prompt
    "achieved_style_alignment": "high|medium|low",
    "notes": ""                        // 1 sentence: what the prompt asked for vs. what the audio delivered
  },

  "audio_engineering": {
    "streaming_readiness": "spotify_ready|too_hot|too_quiet|no_lufs_measured",
    "streaming_readiness_notes": "",   // reference the integrated_lufs vs the -14 LUFS Spotify target
    "clipping_risk": "none|low|high",  // based on true_peak_dbfs
    "compression_character": "very_dynamic|dynamic|balanced|compressed|over_compressed",  // based on crest_factor_db
    "tonal_balance": "bass-heavy|balanced|mid-forward|bright",  // agree with or refine the calculated tonal_balance_label
    "stereo_character": "mono|narrow|balanced|wide",  // interpret lr_correlation and side_energy_ratio
    "mix_notes": ""                    // 1 sentence engineer's summary: what would a mastering engineer say about this?
  },

  "about": "",                         // 1-2 sentences, curator-voiced
  "curator_pitch": "",                 // ONE sentence the artist can paste in outreach
  "best_playlist_buckets": ["...", "...", "..."],  // 3-5 specific playlist types
  "comp_artists": ["...", "..."],      // 2-4 artists this sits next to
  "tags": ["..."]                      // flat, lowercased, deduped union of bucket + primary + secondary + moods + lead instruments + production
}

RULES

""" + _distrokid_bucket_rules() + """

- If the primary curator genre naturally fits under a different DistroKid bucket than what the audio suggests, prefer the bucket that matches the AUDIO. Example: primary "synthpop" -> bucket "Pop" (not "Electronic") if the vocal-forward pop framing dominates.
- BUCKET BOUNDARY RULES (apply in this order; these settle the common ambiguous cases):
  1. Rapped lead vocals -> "Hip Hop/Rap", regardless of the backing style (a rap over swing horns is still Hip Hop/Rap, not Dance).
  2. Instrumental tracks with cinematic, orchestral, or world-instrument texture (flute, strings, ambient pads) -> "New Age" or "Soundtrack", NOT "Folk" or "Pop". Acoustic instrumentation alone does not make a track Folk.
  3. Choose "Alternative" only when the production or songwriting is deliberately unconventional (experimental structure, abrasive or lo-fi textures). Hook-forward, radio-leaning material -> "Pop" even when indie-flavored.
  4. Guitar-band energy with blues or rock drumming -> "Rock" before "Alternative".
- Use Spotify-editorial language for the `primary` field ("indie sleaze", "chillhop", "dark pop"), not Discogs micro-genres.
- Treat `audio_features` as ground truth for objective properties (BPM, key, LUFS, tonal balance, stereo width). Do NOT contradict them.
- Streaming readiness heuristic: integrated_lufs between -16 and -12 is "spotify_ready"; louder than -10 is "too_hot"; quieter than -18 is "too_quiet"; if integrated_lufs is null use "no_lufs_measured".
- Clipping risk heuristic: true_peak_dbfs > -0.3 is "high"; between -1.0 and -0.3 is "low"; <= -1.0 is "none".
- Compression heuristic: crest_factor_db > 18 is "very_dynamic"; 14-18 "dynamic"; 10-14 "balanced"; 7-10 "compressed"; < 7 "over_compressed".
- Stereo heuristic: no `is_stereo` -> "mono"; lr_correlation > 0.9 -> "narrow"; side_energy_ratio > 0.30 -> "wide"; else "balanced".
- If lyrics are present in a stylised dialect or invented language, name it in `lyrics_analysis.notes` (e.g. "Uses Boontling folk dialect").
- If the track is instrumental, set `lyrics_analysis.has_lyrics` to false and leave the sub-fields empty.
- `curator_pitch` must reference either a playlist type or comparable artists (not both).
- If prior submitted genres are provided and the audio supports them, echo them or refine them. If the audio does NOT support them, override and briefly note why in prompt_analysis.notes.
- Return ONLY the JSON object.
""")
    return "\n".join(parts)


def _strip_code_fences(text: str) -> str:
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
        text = text.strip()
    return text


def _create_with_backoff(client: Anthropic, tries: int = 3, **kwargs):
    """Retry transient API failures (rate limits, 5xx, connection drops)
    so one hiccup mid-batch doesn't fail the whole track."""
    import time as _time
    import anthropic as _anthropic
    last = None
    for attempt in range(tries):
        try:
            return client.messages.create(**kwargs)
        except (_anthropic.RateLimitError, _anthropic.APIConnectionError,
                _anthropic.InternalServerError) as e:
            last = e
            wait = 2 ** attempt * 5
            print(f"      transient API error ({type(e).__name__}), retrying in {wait}s...", file=sys.stderr)
            _time.sleep(wait)
    raise last


def _validate_bucket(result: dict) -> str | None:
    """Return a correction message if genre.bucket is off-list, else None.
    Repairs case mismatches silently."""
    g = result.get("genre")
    if not isinstance(g, dict):
        return "Response is missing the `genre` object."
    bucket = g.get("bucket", "")
    if bucket in DISTROKID_GENRES:
        return None
    # Case-insensitive repair.
    for dk in DISTROKID_GENRES:
        if dk.lower() == str(bucket).strip().lower():
            g["bucket"] = dk
            return None
    return (
        f'`genre.bucket` was "{bucket}", which is not a DistroKid category. '
        "Re-emit the FULL JSON object with `genre.bucket` set to the closest "
        "category from the allowed list."
    )


def call_llm(features: dict, metadata: dict, model: str = "claude-opus-4-8",
             base_url: str | None = None, no_think: bool = False,
             providers: list | None = None) -> dict:
    user_prompt = build_user_prompt(features, metadata)

    # Failover chain across multiple providers (see providers.example.json):
    # rolls to the next provider when one hits its quota.
    if providers:
        from llm_providers import call_with_failover
        return call_with_failover(SYSTEM_INSTRUCTIONS, user_prompt, providers,
                                  validate=_validate_bucket, no_think=no_think)

    # Any OpenAI-compatible endpoint (Ollama offline, Groq/Gemini/OpenRouter
    # free tiers). See llm_providers.py for URLs and key handling.
    if base_url:
        from llm_providers import call_openai_compat
        return call_openai_compat(SYSTEM_INSTRUCTIONS, user_prompt, model,
                                  base_url, validate=_validate_bucket,
                                  no_think=no_think)

    client = Anthropic()
    messages = [{"role": "user", "content": user_prompt}]

    for round_ in range(2):  # initial attempt + one corrective retry
        resp = _create_with_backoff(
            client,
            model=model,
            max_tokens=2048,
            system=SYSTEM_INSTRUCTIONS,
            messages=messages,
        )
        text = _strip_code_fences(resp.content[0].text.strip())
        try:
            result = json.loads(text)
        except json.JSONDecodeError as e:
            if round_ == 0:
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"That was not valid JSON ({e}). Return ONLY the corrected JSON object."},
                ]
                continue
            debug = Path("outputs") / "_last_llm_response.txt"
            debug.parent.mkdir(parents=True, exist_ok=True)
            debug.write_text(text, encoding="utf-8")
            raise RuntimeError(f"LLM returned invalid JSON twice. Raw response saved to {debug}") from e

        correction = _validate_bucket(result)
        if correction is None:
            return result
        if round_ == 0:
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": correction},
            ]
        else:
            # Keep the result but flag it rather than failing the track.
            result.setdefault("_warnings", []).append(correction)
            print(f"      WARN: {correction}", file=sys.stderr)
            return result
    return result  # unreachable, keeps type-checkers happy


# ============================ orchestrator ============================


def analyze(
    audio_path: str,
    docs_dir: str | None,
    out_dir: str,
    features_only: bool = False,
    model: str = "claude-opus-4-8",
    base_url: str | None = None,
    dump_prompt: bool = False,
    ingest: str | None = None,
    no_think: bool = False,
    providers: list | None = None,
) -> dict:
    audio = Path(audio_path).resolve()
    if not audio.exists():
        raise FileNotFoundError(audio)

    metadata = load_sidecar(audio, Path(docs_dir) if docs_dir else None)
    display_title = metadata.get("title") or audio.stem

    print(f"[1/3] Audio features: {audio.name}")
    features = extract_audio_features(str(audio))
    m = features["musical"]
    l = features["loudness"]
    print(
        f"      bpm={m['bpm']}  key={m['key']}  "
        f"LUFS={l['integrated_lufs']}  peak={l['true_peak_dbfs']} dBFS  "
        f"crest={l['crest_factor_db']} dB  duration={features['duration_sec']}s"
    )

    out = {
        "source_file": audio.name,
        "title": display_title,
        "suno_prompt": metadata.get("suno_prompt", ""),
        "has_lyrics": bool(metadata.get("lyrics")),
        "audio_features": features,
    }

    if features_only:
        print("[2/3] LLM synthesis skipped (--features-only)")
    elif dump_prompt:
        # Chat-paste workflow: write the exact prompt for ChatGPT/Claude.ai/
        # any web chat. Paste the model's reply into a file, then re-run with
        # --ingest <that file> to merge and validate it.
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        prompt_file = out_path / f"{audio.stem}.prompt.txt"
        prompt_file.write_text(
            "=== PASTE EVERYTHING BELOW THIS LINE INTO THE CHAT ===\n\n"
            + SYSTEM_INSTRUCTIONS + "\n\n"
            + build_user_prompt(features, metadata),
            encoding="utf-8",
        )
        print(f"[2/3] Prompt written -> {prompt_file}")
        print("      Paste it into any LLM chat, save the JSON reply to a file,")
        print(f"      then run again with: --ingest <reply file>")
    elif ingest:
        print(f"[2/3] Ingesting pasted LLM reply: {ingest}")
        text = _strip_code_fences(Path(ingest).read_text(encoding="utf-8-sig").strip())
        try:
            result = json.loads(text)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"{ingest} is not valid JSON ({e}). Make sure you saved ONLY the "
                "model's JSON reply (code fences are okay).") from e
        correction = _validate_bucket(result)
        if correction:
            result.setdefault("_warnings", []).append(correction)
            print(f"      WARN: {correction}", file=sys.stderr)
        out["llm"] = {"model": "pasted-chat-reply", "source": Path(ingest).name}
        out.update(result)
    else:
        print("[2/3] LLM synthesis...")
        result = call_llm(features, metadata, model=model, base_url=base_url,
                          no_think=no_think, providers=providers)
        # Record provenance so results from different models stay comparable.
        used = result.pop("_provider_used", None)
        out["llm"] = {"model": used or model, "endpoint": "failover-chain" if used else (base_url or "anthropic")}
        out.update(result)

    print("[3/3] Writing output...")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    out_file = out_path / f"{audio.stem}.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      saved -> {out_file}")
    return out


def main() -> None:
    # Force UTF-8 stdout/stderr so Unicode filenames (e.g. 夜中) don't crash
    # Windows Python's default cp1252 encoding.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="Audio-engineer-grade genre/metadata finder.")
    ap.add_argument("audio", help="Path to audio file (wav/mp3/flac/m4a)")
    ap.add_argument("--docs", "-d", help="Path to Documents folder with prompt/lyrics docx sidecars", default=None)
    ap.add_argument("--out", "-o", default="Analysis", help="Output directory")
    ap.add_argument("--features-only", action="store_true", help="Skip LLM call, just extract audio features (free, offline)")
    ap.add_argument("--model", default="claude-opus-4-8",
                    help="Model name (Anthropic model, or the provider's model name with --base-url, "
                         "e.g. 'llama3.1:8b' for Ollama, 'llama-3.3-70b-versatile' for Groq)")
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible endpoint instead of Anthropic. Ollama: http://localhost:11434/v1  "
                         "Groq: https://api.groq.com/openai/v1  Gemini: https://generativelanguage.googleapis.com/v1beta/openai  "
                         "(key goes in OPENAI_API_KEY; Ollama needs none)")
    ap.add_argument("--dump-prompt", action="store_true",
                    help="Don't call any LLM — write the exact prompt to a .prompt.txt file "
                         "for pasting into ChatGPT/Claude.ai/any web chat (free)")
    ap.add_argument("--ingest", default=None, metavar="REPLY_FILE",
                    help="Merge a pasted chat reply (JSON) saved to a file, with validation")
    ap.add_argument("--no-think", action="store_true",
                    help="Ask reasoning models (Qwen3 etc.) to skip the thinking block — much faster")
    ap.add_argument("--providers", default=None, metavar="JSON_FILE",
                    help="Failover chain config (see providers.example.json) — rolls to the "
                         "next provider when one hits its rate limit/quota")
    args = ap.parse_args()

    providers = None
    if args.providers:
        providers = json.loads(Path(args.providers).read_text(encoding="utf-8-sig"))

    # Auto-discover docs folder if not provided.
    if not args.docs:
        audio_parent = Path(args.audio).resolve().parent
        # Sibling folder to `Songs/` called `Documents/`.
        guess = audio_parent.parent / "Documents"
        if guess.is_dir():
            args.docs = str(guess)
            print(f"(auto-discovered docs folder: {guess})")

    needs_key = not (args.features_only or args.base_url or args.dump_prompt
                     or args.ingest or providers)
    if needs_key and not os.getenv("ANTHROPIC_API_KEY"):
        print("ERROR: set ANTHROPIC_API_KEY, use --base-url for a free/offline provider, "
              "use --dump-prompt for the chat-paste workflow, or use --features-only.", file=sys.stderr)
        sys.exit(1)

    if not _HAS_PYLN:
        print("WARN: pyloudnorm not installed; LUFS will be null. Install with: pip install pyloudnorm", file=sys.stderr)
    if not _HAS_DOCX and args.docs:
        print("WARN: python-docx not installed; sidecar docx files will be ignored. Install with: pip install python-docx", file=sys.stderr)

    result = analyze(args.audio, args.docs, args.out, args.features_only,
                     model=args.model, base_url=args.base_url,
                     dump_prompt=args.dump_prompt, ingest=args.ingest,
                     no_think=args.no_think, providers=providers)
    print("\n=== RESULT ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
