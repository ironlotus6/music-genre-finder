# Using Genre Finder with Any LLM — Setup & Accuracy Guide

The analyzer has two halves. The **measurement half** (tempo, key, LUFS,
true peak, tonal balance, stereo) is pure math from the audio file — it is
identical no matter which LLM you use, or none at all. The **synthesis
half** (genre call, moods, comp artists, curator pitch) is done by an LLM,
and this guide covers running that half on whatever service or local model
you have.

One rule covers almost everything: any provider with an OpenAI-compatible
API works via `--base-url`. The API key (if the provider needs one) goes in
the `OPENAI_API_KEY` environment variable.

---

## Option 1 — LM Studio (local, free, offline)

1. In LM Studio, download/load your model (e.g. Qwen3 35B A3B).
2. Open the **Developer** tab and click **Start Server**. Default address
   is `http://localhost:1234`. Note the **model identifier** shown in the
   server panel — you must pass that exact string as `--model`.
3. In the model's load settings, set **context length to at least 8192**
   (16384 is safer) — the prompt includes full lyrics and can be long.
   If the context is too short the reply gets cut off and the run fails.
4. Run:

```powershell
cd genre-finder
python batch_analyze.py "C:\Music\Songs" --base-url http://localhost:1234/v1 --model qwen/qwen3-35b-a3b --out "C:\Music\Analysis\lmstudio_run"
```

(Replace the `--model` value with the identifier LM Studio displays —
copy it exactly.) No API key needed; nothing leaves the machine.

## Option 2 — Ollama (local, free, offline)

```powershell
ollama pull qwen2.5:14b
python batch_analyze.py "C:\Music\Songs" --base-url http://localhost:11434/v1 --model qwen2.5:14b
```

## Option 3 — Free cloud tiers

| Provider | --base-url | --model | Free allowance* |
|---|---|---|---|
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-2.5-flash` | ~1,500 req/day |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` | ~1,000 req/day |
| OpenRouter | `https://openrouter.ai/api/v1` | any `:free` model | 50–1,000 req/day |

*Limits change; check the provider's page. Put the key in `OPENAI_API_KEY`.
The script retries automatically when free tiers rate-limit.

## Option 4 — Paid APIs

- **Anthropic (default, no flags):** `$env:ANTHROPIC_API_KEY = "..."` then
  run normally. This is the reference-quality path.
- **OpenAI API:** `--base-url https://api.openai.com/v1 --model gpt-5.5`
  with an OpenAI key in `OPENAI_API_KEY`. (Note: ChatGPT Plus is NOT an
  API subscription — the API is billed separately.)

## Option 5 — ChatGPT / Claude.ai / any web chat (no API at all)

For one-off tracks, use the paste workflow (single-track script only):

```powershell
# 1. Write the exact prompt to a text file (no LLM called, free):
python genre_finder.py "C:\Music\Songs\Meadows.wav" --dump-prompt --out "C:\Music\Analysis\chat_run"

# 2. Open the .prompt.txt it created, paste the whole thing into ChatGPT.
# 3. Save the model's JSON reply to a file, e.g. reply.txt (code fences are fine).
# 4. Merge + validate:
python genre_finder.py "C:\Music\Songs\Meadows.wav" --ingest reply.txt --out "C:\Music\Analysis\chat_run"
```

The ingest step validates the genre bucket against the DistroKid list the
same way the API path does.

---

## Keeping results accurate across different models

Built into the tool (nothing to do):

- **Objective numbers never vary.** BPM, key, LUFS, true peak, bands, and
  stereo metrics come from the audio math, not the LLM. Any two runs on the
  same file agree on these regardless of model.
- **The engineering verdicts are formula-driven.** Streaming readiness,
  clipping risk, and compression character follow fixed numeric thresholds
  spelled out in the prompt — a competent model just applies them.
- **The genre bucket is enforced.** Whatever the model answers is checked
  against the fixed DistroKid list; case errors are auto-repaired, off-list
  answers trigger a corrective retry, and anything still wrong is flagged
  in a `_warnings` field instead of silently passing.
- **Provenance is recorded.** Every output JSON contains an `llm` block
  naming the model and endpoint that produced it, so mixed-model result
  sets stay sortable.
- **Low temperature.** OpenAI-compatible requests are sent at 0.3 for
  consistent, repeatable answers.

Judgment calls (what actually differs between models):

- The **model-sensitive fields** are `comp_artists`, `curator_pitch`,
  `best_playlist_buckets`, and fine sub-genre wording. Big models (Claude,
  Gemini Flash, Llama 70B, Qwen 30B+) know the music landscape well; small
  local models (8B class) produce plausible-sounding but shakier comps.
- **Use one model for a whole album.** Don't mix providers within a batch
  you plan to compare track-to-track — genre vocabulary drifts slightly
  between models even when the calls agree.
- **Spot-check before trusting a new model.** Run 2–3 tracks you know well
  and compare against the reference reads (the `Analysis\classified`
  folder was produced by Claude at full quality). If the bucket and primary
  genre match on the known tracks, the model is fine for the rest.
- **Watch the confidence field and `_warnings`.** A model that frequently
  triggers bucket corrections or returns low confidence on tracks that
  should be obvious is too small for the job.
- Minimum recommended sizes: any flagship cloud model, or a local model of
  roughly **14B+ for casual use, 30B+ for results you'd hand to a curator**.
