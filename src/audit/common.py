"""Shared helpers: project paths, config, JSONL rows, hashing."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Keep every model download inside the project folder.
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))

import yaml  # noqa: E402

DATA = ROOT / "data"
RESULTS = ROOT / "results"


def load_config() -> dict:
    with open(ROOT / "configs" / "experiment.yaml") as f:
        return yaml.safe_load(f)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def word_count(text: str) -> int:
    return len(text.split())
