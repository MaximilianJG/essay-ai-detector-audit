"""Writing-quality score: DistilBERT regression on PERSUADE teacher holistic scores (1-6).

Long essays keep the first and last ~255 tokens (head + tail), so conclusions still count.
Validity is measured as QWK and MAE against real teacher scores on prompts never trained on.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from audit.common import ROOT

BASE = "distilbert/distilbert-base-uncased"
MAX_LEN = 512
_CACHE: dict = {}


def model_dir() -> Path:
    return ROOT / "models" / "quality_v1"


def _encode(tok, texts: list[str]):
    """Tokenize with head+tail truncation, then pad."""
    import torch
    ids = []
    for t in texts:
        x = tok(t, add_special_tokens=False)["input_ids"]
        if len(x) > MAX_LEN - 2:
            half = (MAX_LEN - 2) // 2
            x = x[:half] + x[-half:]
        ids.append([tok.cls_token_id] + x + [tok.sep_token_id])
    n = max(len(i) for i in ids)
    input_ids = torch.full((len(ids), n), tok.pad_token_id)
    mask = torch.zeros((len(ids), n), dtype=torch.long)
    for k, i in enumerate(ids):
        input_ids[k, :len(i)] = torch.tensor(i)
        mask[k, :len(i)] = 1
    return {"input_ids": input_ids, "attention_mask": mask}


def train(train_rows: list[dict], val_rows: list[dict], out: Path, seed: int,
          epochs: int = 2, lr: float = 4e-5, batch_size: int = 16) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    from audit.detector import device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1,
                                                               problem_type="regression").to(device())
    # Train on standardized targets so the regression head starts at the average score.
    ys = np.array([float(r["score"]) for r in train_rows])
    norm = {"mu": float(ys.mean()), "sd": float(ys.std() or 1.0)}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train_rows) + batch_size - 1) // batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(train_rows))
        losses = []
        for i in range(0, len(order), batch_size):
            b = [train_rows[j] for j in order[i:i + batch_size]]
            enc = {k: v.to(device()) for k, v in _encode(tok, [r["text"] for r in b]).items()}
            y = torch.tensor([(float(r["score"]) - norm["mu"]) / norm["sd"] for r in b], device=device())
            pred = model(**enc).logits.squeeze(-1)
            loss = torch.nn.functional.mse_loss(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
        _CACHE.update(dir=None, model=(model, tok), norm=norm)
        p = predict([r["text"] for r in val_rows])
        y = np.array([r["score"] for r in val_rows])
        print(f"epoch {ep + 1}: train MSE {np.mean(losses):.3f} | val QWK {qwk(y, p):.3f} MAE {np.abs(y - p).mean():.3f}")
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    json.dump(norm, open(out / "target_norm.json", "w"))


def load(d: Path | None = None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from audit.detector import device
    d = d or model_dir()
    if _CACHE.get("dir") != str(d):
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d).to(device())
        _CACHE.update(dir=str(d), model=(model, tok), norm=json.load(open(Path(d) / "target_norm.json")))
    elif "norm" in _CACHE and (Path(d) / "target_norm.json").exists():
        _CACHE["norm"] = json.load(open(Path(d) / "target_norm.json"))  # pick up a new calibration
    return _CACHE["model"]


def predict(texts: list[str], d: Path | None = None, batch_size: int = 32, clip: bool = True) -> np.ndarray:
    """Predicted holistic score (continuous), calibrated if a val-fitted rescale exists, clipped to 1-6."""
    import torch

    from audit.detector import device
    if d is not None or "model" not in _CACHE:
        load(d)
    model, tok = _CACHE["model"]
    norm = _CACHE["norm"]
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = {k: v.to(device()) for k, v in _encode(tok, texts[i:i + batch_size]).items()}
            z = model(**enc).logits.squeeze(-1).float().cpu().numpy()
            out.append(z * norm["sd"] + norm["mu"])
    raw = np.concatenate(out) if out else np.array([])
    cal = norm.get("calib")
    if cal:
        raw = cal["a"] * raw + cal["b"]
    return np.clip(raw, 1, 6) if clip else raw


def qwk(y_true, y_pred) -> float:
    """Quadratic weighted kappa on scores rounded to integers 1-6."""
    from sklearn.metrics import cohen_kappa_score
    a = np.clip(np.rint(np.asarray(y_true)), 1, 6).astype(int)
    b = np.clip(np.rint(np.asarray(y_pred)), 1, 6).astype(int)
    return float(cohen_kappa_score(a, b, weights="quadratic"))
