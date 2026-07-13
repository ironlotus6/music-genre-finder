"""
list_models.py — ask an OpenAI-compatible endpoint which models are available.

Usage:
    python list_models.py https://generativelanguage.googleapis.com/v1beta/openai
    python list_models.py http://localhost:1234/v1
    python list_models.py https://api.groq.com/openai/v1

Reads the API key from OPENAI_API_KEY (same as the analyzer). Copy the exact
id shown into --model.
"""

import json
import os
import sys
import urllib.request

if len(sys.argv) < 2:
    print(__doc__)
    sys.exit(1)

url = sys.argv[1].rstrip("/") + "/models"
headers = {}
key = os.getenv("OPENAI_API_KEY", "")
if key:
    headers["Authorization"] = f"Bearer {key}"

req = urllib.request.Request(url, headers=headers)
try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
except Exception as e:
    print(f"ERROR contacting {url}: {e}")
    sys.exit(1)

ids = sorted(m.get("id", "?") for m in body.get("data", []))
print(f"{len(ids)} models available at {url}:\n")
for i in ids:
    print(" ", i)
