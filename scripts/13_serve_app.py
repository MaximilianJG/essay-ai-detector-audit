"""Step 13: start the local web page at http://127.0.0.1:8017 (this computer only).

Usage: python scripts/13_serve_app.py [--port 8017]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import uvicorn  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8017)
    a = ap.parse_args()
    from app.server import app  # noqa: E402
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="info")
