"""
check_llm.py - find out WHY the LLM call fails.

Run from the project folder:   python check_llm.py

It reads .streamlit/secrets.toml (or the LLM_* environment variables), asks the
provider for its list of models, then sends one tiny test question.
It never prints your key.
"""
import os
import tomllib
from pathlib import Path

from openai import OpenAI

# 1. Read the settings from secrets.toml, falling back to environment variables.
settings = {}
secrets_file = Path(".streamlit/secrets.toml")
if secrets_file.exists():
    settings = tomllib.loads(secrets_file.read_text(encoding="utf-8"))
else:
    print("Note: .streamlit/secrets.toml not found, using environment variables.")

key = str(settings.get("LLM_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
base_url = str(settings.get("LLM_BASE_URL") or os.getenv("LLM_BASE_URL") or "").strip()
model = str(settings.get("LLM_MODEL") or os.getenv("LLM_MODEL") or "").strip()

# 2. Check the values for the usual mistakes (without revealing the key).
print(f"Key found       : {'yes' if key else 'NO'}  (length {len(key)}, starts with '{key[:4]}')")
print(f"Base URL        : {base_url or 'MISSING'}")
print(f"Model           : {model or 'MISSING'}")
if not key.startswith("gsk_"):
    print("WARNING: a Groq key should start with 'gsk_'. Did you paste the wrong value?")
if key != key.strip('"\' '):
    print("WARNING: the key contains stray quotes or spaces.")
if "PASTE" in key.upper():
    print("WARNING: the key is still the placeholder text. Paste your real key.")
if not base_url.rstrip("/").endswith("/openai/v1"):
    print("WARNING: the Groq base URL should end with /openai/v1")

client = OpenAI(api_key=key, base_url=base_url or None)

# 3. Ask the provider which models are available.
print("\n--- Available models ---")
try:
    names = sorted(m.id for m in client.models.list().data)
    for n in names:
        print(" ", n)
    if model and model not in names:
        print(f"\nPROBLEM: '{model}' is NOT in this list. Put one of these names in LLM_MODEL.")
except Exception as err:
    print(f"Could not list models -> {type(err).__name__}: {err}")

# 4. Send one tiny test question.
print("\n--- Test question ---")
try:
    reply = client.chat.completions.create(
        model=model, max_tokens=1000,
        messages=[{"role": "user", "content": "Say hello in three words."}])
    text = (reply.choices[0].message.content or "").strip()
    print("SUCCESS:" if text else "EMPTY ANSWER (a thinking model used all tokens):", text)
except Exception as err:
    print(f"FAILED -> {type(err).__name__}: {err}")