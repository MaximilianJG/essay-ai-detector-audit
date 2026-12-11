"""DistilBERT AI-text detector: fine-tune, score, threshold at a fixed FPR."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from audit.common import ROOT, load_config

_CACHE: dict = {}


def device():
    import torch
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def train(train_rows: list[dict], val_rows: list[dict], out_dir: Path, seed: int) -> None:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    c = load_config()["detector"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(c["base"])
    model = AutoModelForSequenceClassification.from_pretrained(c["base"], num_labels=2).to(device())

    def batches(rows, shuffle):
        idx = np.random.permutation(len(rows)) if shuffle else np.arange(len(rows))
        return DataLoader([rows[i] for i in idx], batch_size=c["batch_size"], shuffle=False,
                          collate_fn=lambda b: (tok([r["text"] for r in b], truncation=True,
                                                    max_length=c["max_len"], padding=True,
                                                    return_tensors="pt"),
                                                torch.tensor([r["label"] for r in b])))

    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=0.01)
    steps = c["epochs"] * ((len(train_rows) + c["batch_size"] - 1) // c["batch_size"])
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    for ep in range(c["epochs"]):
        model.train()
        losses = []
        for enc, y in batches(train_rows, shuffle=True):
            out = model(**{k: v.to(device()) for k, v in enc.items()}, labels=y.to(device()))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(out.loss.item())
        _CACHE.clear()
        _CACHE["model"] = (model, tok)
        p = score([r["text"] for r in val_rows])
        y = np.array([r["label"] for r in val_rows])
        print(f"epoch {ep + 1}: train loss {np.mean(losses):.4f} | val AUROC {auroc(y, p):.4f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)


def load(model_dir: Path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if _CACHE.get("dir") != str(model_dir):
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device())
        _CACHE.update(dir=str(model_dir), model=(model, tok))
    return _CACHE["model"]


def score(texts: list[str], model_dir: Path | None = None, batch_size: int = 32) -> np.ndarray:
    """Probability that each text is AI-written."""
    import torch
    if model_dir is not None:
        load(model_dir)
    model, tok = _CACHE["model"]
    model.eval()
    max_len = load_config()["detector"]["max_len"]
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt")
            logits = model(**{k: v.to(device()) for k, v in enc.items()}).logits
            out.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def threshold_at_fpr(p_human: np.ndarray, fpr: float) -> float:
    """Smallest threshold t with share(p_human > t) <= fpr."""
    return float(np.quantile(p_human, 1 - fpr, method="higher"))


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def model_dir(name: str) -> Path:
    return ROOT / "models" / name
