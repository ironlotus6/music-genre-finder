# Genre Finder

**Audio-engineer-grade genre analyzer for MP3/WAV — with multi-model LLM consensus.**

Point it at a track (or a folder of tracks) and get a structured JSON report:
objective audio measurements a mastering engineer would recognize, plus a
genre classification designed for real music-distribution workflows — a
DistroKid-compliant bucket for submission and a curator-language sub-genre
for playlist pitching.

Built for an independent-artist workflow where AI-generated music gets
self-mastered and released: the analyzer reads the audio, any generation
prompt/lyrics sidecar documents, and produces metadata ready for
distribution and curator outreach.

## What it measures (no LLM involved — pure signal analysis)

| Metric | Why it matters |
|---|---|
| Integrated LUFS | Streaming loudness; Spotify normalizes to −14 LUFS |
| True peak (dBTP) | 4× oversampled inter-sample peak — what streaming limiters actually act on |
| Crest factor | Dynamics: dynamic vs over-compressed |
| Band energy (7 bands) | Power-spectrum tonal balance, sub-bass → brilliance |
| Key & BPM | Krumhansl-Schmuckler key estimation, beat tracking |
| Stereo character | L/R correlation + mid/side energy ratio |

## What the LLM adds

Genre (bucket + curator sub-genre + confidence), mood, instrumentation,
production character, lyric themes, comp artists, playlist targets, and a
one-line curator pitch — synthesized from the measurements plus optional
prompt/lyrics documents, under strict rules: measurements are ground truth,
the genre bucket is validated against a fixed list, and boundary cases are
settled by explicit disambiguation rules.

## Multi-model consensus (the accuracy story)

Any OpenAI-compatible endpoint works, so the same track can be classified by
several independent models and merged by majority vote:

```
python batch_analyze.py "C:\Music\Songs" --base-url <provider> --model <model> --out runA
...run again with other providers...
python consensus.py runA runB runC --out consensus
python compare_runs.py runA runB runC          # per-track agreement table
```

On a real 20-track library, five models (Claude, Hermes-405B, Gemini,
Gemma-4, Qwen3-35B) produced 10 unanimous calls, 5 clear majorities, and 5
genuinely ambiguous tracks — automatically flagged for human review instead
of silently guessed.

## Runs on anything

| Route | Example |
|---|---|
| Anthropic API | default (`ANTHROPIC_API_KEY`) |
| Google Gemini / Gemma free tier | `--base-url https://generativelanguage.googleapis.com/v1beta/openai` |
| Groq / OpenRouter free tiers | `--base-url https://api.groq.com/openai/v1` |
| Local — LM Studio / Ollama | `--base-url http://localhost:1234/v1` (fully offline) |
| Failover chain | `--providers providers.json` — auto-rolls to the next provider on quota |
| No API at all | `--dump-prompt` → paste into any chatbot → `--ingest reply.txt` |
| Features only | `--features-only` — measurements with zero LLM cost |

Reasoning models are handled (thinking-block stripping, `--no-think` fast
mode), transient failures retry with backoff, batches resume with
`--skip-existing`, and every output records which model produced it.

## Quick start

```
pip install -r requirements.txt
python genre_finder.py song.wav --features-only          # free, offline
python genre_finder.py song.wav                          # + genre synthesis
python batch_analyze.py ./album --out ./analysis         # whole folder + CSV
```

Optional sidecar documents (`{title} - Prompt and Lyrics.docx` in a
`Documents/` folder next to `Songs/`) are auto-discovered and measurably
improve classification — in testing, prompt context flipped an
audio-only "synthpop" misread into the correct flute-led cinematic/new-age
call.

## Toolkit

- `genre_finder.py` — single-track analyzer
- `batch_analyze.py` — folder batch + summary CSV
- `consensus.py` — multi-run majority-vote merger with review flags
- `compare_runs.py` — cross-model QA: agreement table + human-review list
- `llm_providers.py` — OpenAI-compatible provider layer + failover
- `listen_test.py` — experimental: send actual audio to Gemini and let it listen
- `list_models.py` — discover model IDs on any endpoint

MIT licensed.
