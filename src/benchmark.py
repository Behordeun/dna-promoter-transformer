"""Baselines, ablations and multi-seed evaluation for the promoter models.

Answers four questions a single run cannot:

1. Does the conv stem help?            (transformer with / without the stem)
2. What does attention add?            (plain CNN of similar size)
3. Is any deep model needed at all?    (logistic regression on k-mer counts)
4. How much do the numbers move by seed?  (mean and SD over several seeds)

Every method sees exactly the same data and protocol as the main models:
E. coli uses the same stratified 10-fold CV; the human set uses the official
train/test split with a validation slice for early stopping.

Run:
    python -m src.benchmark ecoli --seeds 5
    python -m src.benchmark human --seeds 3 --models cnn kmer transformer noconv
Results are written to results/<dataset>.json after every finished run.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.data import load_promoters
from src.data_human import SEQ_LEN as HUMAN_LEN
from src.data_human import VOCAB_SIZE as HUMAN_VOCAB
from src.data_human import load_human_promoters
from src.model import Config, MotifCNN, PromoterTransformer
from src.train import _stratified_folds, _train_one
from src.train_human import _metrics, split_indices, train_human

RESULTS = Path("results")

ModelFactory = Callable[[Config], nn.Module]
FACTORIES: dict[str, ModelFactory] = {
    "transformer": PromoterTransformer,
    "noconv": lambda cfg: PromoterTransformer(replace(cfg, use_conv=False)),
    "cnn": MotifCNN,
}


def kmer_features(x: torch.Tensor, k: int) -> np.ndarray:
    """Normalised ACGT k-mer counts. Token ids >= 4 (N / unknown) are never counted:
    any window containing one is skipped, so the feature space is always 4**k."""
    arr = x.numpy()
    index = {kmer: i for i, kmer in enumerate(itertools.product(range(4), repeat=k))}
    feats = np.zeros((arr.shape[0], len(index)), dtype=np.float32)
    for row, seq in enumerate(arr):
        for start in range(len(seq) - k + 1):
            window = tuple(int(b) for b in seq[start : start + k])
            if max(window) < 4:
                feats[row, index[window]] += 1.0
    feats /= np.maximum(feats.sum(axis=1, keepdims=True), 1.0)
    return feats


def _logreg(c: float = 10.0) -> Any:
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=c, max_iter=2000)


def ecoli_errors(model_name: str, seed: int, k: int = 10) -> int:
    """Pooled 10-fold CV errors on the 106 E. coli sequences."""
    cfg = Config(seed=seed)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    x, y = load_promoters()
    folds = _stratified_folds(y, k, rng)
    feats = kmer_features(x, 3) if model_name == "kmer" else None
    errors = 0
    for i, test_idx in enumerate(folds):
        train_idx = torch.cat([f for j, f in enumerate(folds) if j != i])
        if feats is not None:
            clf = _logreg().fit(feats[train_idx.numpy()], y[train_idx].numpy())
            preds = torch.tensor(clf.predict(feats[test_idx.numpy()]))
        else:
            model = FACTORIES[model_name](cfg)
            _train_one(model, x[train_idx], y[train_idx], cfg)
            model.eval()
            with torch.no_grad():
                preds = model(x[test_idx]).argmax(dim=1)
        errors += int((preds != y[test_idx]).sum().item())
    return errors


def human_metrics(model_name: str, seed: int, epochs: int, k: int = 5) -> dict[str, float]:
    if model_name == "kmer":
        (x_tr, y_tr), (x_te, y_te) = load_human_promoters()
        # Same 90% training slice as the neural models, so the comparison is like for like.
        tr_idx, _ = split_indices(len(x_tr), seed)
        clf = _logreg().fit(kmer_features(x_tr[tr_idx], k), y_tr[tr_idx].numpy())
        preds = torch.tensor(clf.predict(kmer_features(x_te, k)))
        return _metrics(preds, y_te)
    cfg = Config(
        seq_len=HUMAN_LEN, vocab_size=HUMAN_VOCAB, d_model=64, n_heads=4, n_layers=2,
        d_ff=128, dropout=0.2, batch_size=128, epochs=epochs, lr=5e-4, weight_decay=1e-3,
        seed=seed,
    )
    return train_human(cfg, model_factory=FACTORIES[model_name], verbose=False)


def summarise(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": float(len(values)),
    }


def _save(name: str, payload: dict[str, Any]) -> None:
    """Merge this run's models into any saved results, then replace the file atomically."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    merged: dict[str, Any] = {"seeds": payload["seeds"], "runs": {}, "summary": {}}
    if path.exists():
        old = json.loads(path.read_text())
        merged["runs"].update(old.get("runs", {}))
        merged["summary"].update(old.get("summary", {}))
    merged["runs"].update(payload["runs"])
    merged["summary"].update(payload["summary"])
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merged, indent=2))
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ecoli", "human"])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--models", nargs="+", choices=[*FACTORIES, "kmer"],
        default=["transformer", "noconv", "cnn", "kmer"],
    )
    parser.add_argument("--epochs", type=int, default=15, help="human set only")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    args.models = list(dict.fromkeys(args.models))  # drop duplicates, keep order

    out: dict[str, Any] = {"seeds": list(range(args.seeds)), "runs": {}, "summary": {}}
    runs: dict[str, list[dict[str, float]]] = {m: [] for m in args.models}
    out["runs"] = runs
    for model_name in args.models:
        for seed in range(args.seeds):
            t0 = time.time()
            if args.dataset == "ecoli":
                err = ecoli_errors(model_name, seed)
                rec = {"seed": float(seed), "errors": float(err), "total": 106.0}
            else:
                rec = {"seed": float(seed), **human_metrics(model_name, seed, args.epochs)}
            rec["seconds"] = round(time.time() - t0, 1)
            runs[model_name].append(rec)
            print(model_name, rec, flush=True)
            _save(args.dataset, out)
        key = "errors" if args.dataset == "ecoli" else "acc"
        summary = summarise([r[key] for r in runs[model_name]])
        print(f"== {model_name}: {key} mean={summary['mean']:.4f} sd={summary['sd']:.4f}", flush=True)
        out["summary"][model_name] = summary
        _save(args.dataset, out)


if __name__ == "__main__":
    main()
