"""Step 15: build the Canvas submission zip (report/submission_code.zip).

Includes: code, configs, tests, app, slides, README, generated data, Pangram cache, results, report.
Excludes: models/ (re-downloadable), .venv/, .env and other secrets, the raw PERSUADE CSV and the
derived data/processed/ copy (rebuilt by step 1), git internals, caches, the user's own writing.
Usage: python scripts/15_package.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "submission_code.zip"
INCLUDE = ["README.md", "pyproject.toml", "requirements-lock.txt", "TIMESHEET.md", "PROVENANCE.md", "configs", "src", "scripts",
           "tests", "app", "slides", "results", "report/report.md", "report/report.pdf",
           "data/ai", "data/attacked", "data/pangram_cache", "data/human/toefl/all_data.json",
           "agent/notes/2026-12-07_scope_change_humanizer_declined.md"]
EXCLUDE_PARTS = {".venv", "__pycache__", ".pytest_cache", ".git", "models", ".cache", "own", "persuade_download",
                 "asap"}  # ASAP-AES: Kaggle terms forbid redistribution
EXCLUDE_NAMES = {".env", ".DS_Store", "settings.local.json", "submission_code.zip"}


def files():
    for item in INCLUDE:
        p = ROOT / item
        if not p.exists():
            print(f"skip (missing): {item}")
            continue
        for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
            rel = f.relative_to(ROOT)
            if f.is_file() and not (set(rel.parts) & EXCLUDE_PARTS) and f.name not in EXCLUDE_NAMES:
                yield f, rel


def main() -> None:
    n = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f, rel in files():
            z.write(f, Path("humanizer-audit") / rel)
            n += 1
    names = zipfile.ZipFile(OUT).namelist()
    assert not any(x.endswith("/.env") or "PANGRAM_API_KEY=" in x for x in names)
    print(f"wrote {OUT.relative_to(ROOT)}: {n} files, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
