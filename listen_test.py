"""
listen_test.py — experimental: let an audio-capable LLM actually LISTEN.

Sends a downsampled excerpt of the track to Google's Gemini API (native
audio input) and asks for a genre read. Compare this against the
feature-based read from genre_finder.py — the model hears instrumentation,
groove, and production directly instead of inferring them from numbers.

Usage (uses the same OPENAI_API_KEY env var as the analyzer — your
AI Studio key):
    python listen_test.py "C:\\\\Music\\\\Songs\\Meadows - 48kHz 24-bit - RELEASE COPY.wav"
    python listen_test.py "...\\track.wav" --model gemini-flash-latest --seconds 90

Free-tier friendly: one request per track, ~2 MB upload (60s mono 16kHz).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import urllib.request

import librosa
import numpy as np
import soundfile as sf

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

PROMPT = """Listen to this music excerpt carefully. Return ONLY a JSON object:
{
  "genre": {
    "bucket": "...",     // one of: %s
    "primary": "...",    // curator-language sub-genre
    "confidence": 0.0
  },
  "lead_instruments": ["..."],
  "vocals": "none|male|female|mixed|processed",
  "mood": ["...", "..."],
  "what_i_heard": ""     // 1-2 sentences describing the actual sound
}""" % ", ".join(f'"{g}"' for g in DISTROKID_GENRES)


def excerpt_wav_bytes(path: str, seconds: int) -> bytes:
    """Middle `seconds` of the track as 16 kHz mono 16-bit WAV bytes."""
    y, sr = librosa.load(path, sr=16000, mono=True)
    total = len(y) / 16000
    if total > seconds:
        start = int((total - seconds) / 2 * 16000)
        y = y[start:start + seconds * 16000]
    buf = io.BytesIO()
    sf.write(buf, y, 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="Genre read by actually listening (Gemini audio input).")
    ap.add_argument("audio", help="Audio file (wav/mp3/flac)")
    ap.add_argument("--model", default="gemini-flash-latest")
    ap.add_argument("--seconds", type=int, default=60, help="Excerpt length (default 60)")
    args = ap.parse_args()

    key = os.getenv("OPENAI_API_KEY", "")
    if not key:
        print("ERROR: set OPENAI_API_KEY to your Google AI Studio key.", file=sys.stderr)
        sys.exit(1)

    print(f"[1/2] Extracting {args.seconds}s excerpt (16 kHz mono)...")
    wav = excerpt_wav_bytes(args.audio, args.seconds)
    print(f"      {len(wav) / 1e6:.1f} MB upload")

    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{args.model}:generateContent?key={key}")
    payload = {
        "contents": [{
            "parts": [
                {"text": PROMPT},
                {"inline_data": {"mime_type": "audio/wav",
                                 "data": base64.b64encode(wav).decode("ascii")}},
            ]
        }],
        "generationConfig": {"temperature": 0.3, "response_mime_type": "application/json"},
    }

    print(f"[2/2] Asking {args.model} to listen...")
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print(f"ERROR HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}", file=sys.stderr)
        sys.exit(1)

    text = body["candidates"][0]["content"]["parts"][0]["text"]
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        print("Model reply was not clean JSON; raw reply:\n" + text)
        sys.exit(1)

    bucket = (result.get("genre") or {}).get("bucket", "")
    if bucket not in DISTROKID_GENRES:
        result.setdefault("_warnings", []).append(f'bucket "{bucket}" is not on the DistroKid list')

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
