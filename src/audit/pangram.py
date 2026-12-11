"""Pangram Inference API client with a content-hash cache and a hard budget cap.

Docs (checked 2026-12-07): POST https://text.external-api.pangram.com/task {"text": ...}
-> {"task_id"}; poll GET /task/<id> until stage is STAGE_SUCCESS or STAGE_FAILED.
One billable unit per started 1,000-word block (our essays are < 1,000 words -> 1 unit).
The API has no model-pinning parameter; every response's `version` is stored and reported.

Rules: every call goes through the cache (data/pangram_cache/<sha256>.json, raw JSON kept),
so no text is ever paid for twice. The key is read from .env and never printed.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

import requests

from audit.common import DATA, ROOT, load_config, text_hash

BASE = "https://text.external-api.pangram.com"
CACHE = DATA / "pangram_cache"


def _key() -> str:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    key = os.environ.get("PANGRAM_API_KEY")
    if not key:
        raise SystemExit("PANGRAM_API_KEY missing: add it to .env (never commit it)")
    return key


def cached(text: str) -> dict | None:
    p = CACHE / f"{text_hash(text)}.json"
    return json.load(open(p)) if p.exists() else None


def spent() -> int:
    """Billed checks so far = cache entries + logged forced repeats."""
    n = len(list(CACHE.glob("*.json")))
    log = CACHE / "repeats.jsonl"
    return n + (sum(1 for _ in open(log)) if log.exists() else 0)


def budget_cap() -> int:
    c = load_config()["pangram"]
    return c["pilot_checks"] + c.get("determinism_repeats", 0) + c["main_checks"]


def _call(text: str, key: str) -> dict:
    h = {"Content-Type": "application/json", "x-api-key": key}
    for attempt in range(6):
        r = requests.post(f"{BASE}/task", json={"text": text, "public_dashboard_link": False},
                          headers=h, timeout=60)
        if r.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        break
    task_id = r.json()["task_id"]
    for _ in range(240):
        g = requests.get(f"{BASE}/task/{task_id}", headers={"x-api-key": key}, timeout=60)
        if g.status_code == 429:
            time.sleep(2)
            continue
        g.raise_for_status()
        res = g.json()
        if res.get("stage") in ("STAGE_SUCCESS", "STAGE_FAILED"):
            res["task_id"] = task_id
            return res
        time.sleep(1)
    raise TimeoutError(f"Pangram task {task_id} did not finish")


def detect(text: str, row_id: str, force_repeat: bool = False) -> dict:
    """Return Pangram's result for `text`, from cache if possible.

    force_repeat=True re-bills an already-cached text once (determinism check) and logs it
    to repeats.jsonl instead of overwriting the cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    hit = cached(text)
    if hit and not force_repeat:
        return hit["response"]
    if spent() >= budget_cap():
        raise SystemExit(f"Pangram budget cap reached ({budget_cap()} checks in config)")
    res = _call(text, _key())
    entry = {"row_id": row_id, "sha256": text_hash(text), "requested_at":
             datetime.now(timezone.utc).isoformat(), "response": res}
    if force_repeat:
        with open(CACHE / "repeats.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
    else:
        with open(CACHE / f"{text_hash(text)}.json", "w") as f:
            json.dump(entry, f)
    return res
