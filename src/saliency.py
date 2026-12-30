"""Where does the E. coli model look? Gradient x input attribution per position.

For each CV fold the model is trained on the other nine folds and attributes
only its held-out promoters, so the attribution is never computed on
sequences the model trained on. The window is positions -50..-1, +1..+7
(no position 0). The textbook sigma-70 boxes sit near -35 (about -36..-31)
and -10 (about -12..-7); these are approximate, so the report is the share of
attribution inside those windows against the 12/57 = 21% a uniform profile
would put there.

Run:
    python -m src.saliency --seeds 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data import SEQ_LEN, load_promoters
from src.model import Config, PromoterTransformer
from src.train import _stratified_folds, _train_one

BOX_35 = range(14, 20)  # indices of positions -36..-31
BOX_10 = range(38, 44)  # indices of positions -12..-7


def attribution(model: PromoterTransformer, x: torch.Tensor) -> np.ndarray:
    """|gradient x embedding| of the promoter logit, summed over embedding dims."""
    model.eval()
    emb = model.token_embed(x).detach().requires_grad_(True)
    h = emb
    if model.conv is not None:
        h = model.conv(h.transpose(1, 2)).transpose(1, 2)
    h = torch.cat([model.cls_token.expand(x.size(0), -1, -1), h], dim=1) + model.pos_embed
    logits = model.head(model.norm(model.encoder(h)[:, 0, :]))
    logits[:, 1].sum().backward()
    assert emb.grad is not None
    out: np.ndarray = (emb.grad * emb).abs().sum(dim=2).detach().numpy()
    return out


def run(seed: int, k: int = 10) -> np.ndarray:
    cfg = Config(seed=seed)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    x, y = load_promoters()
    folds = _stratified_folds(y, k, rng)
    rows = []
    for i, test_idx in enumerate(folds):
        train_idx = torch.cat([f for j, f in enumerate(folds) if j != i])
        model = PromoterTransformer(cfg)
        _train_one(model, x[train_idx], y[train_idx], cfg)
        promoters = test_idx[y[test_idx] == 1]
        rows.append(attribution(model, x[promoters]))
    return np.concatenate(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")

    profiles, shares = [], []
    for seed in range(args.seeds):
        a = run(seed)
        a = a / np.maximum(a.sum(axis=1, keepdims=True), 1e-12)
        profile = a.mean(axis=0)
        profiles.append(profile)
        share = float(sum(profile[i] for i in (*BOX_35, *BOX_10)))
        shares.append(share)
        print(f"seed {seed}: attribution share in -35/-10 windows = {share:.3f}", flush=True)
    mean_profile = np.mean(profiles, axis=0)
    args.out.mkdir(exist_ok=True)
    json_tmp = args.out / "saliency.json.tmp"
    json_tmp.write_text(json.dumps({
        "box_window_share_per_seed": shares,
        "uniform_expectation": 12 / SEQ_LEN,
        "mean_profile": mean_profile.tolist(),
    }, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pos = [i - 50 if i < 50 else i - 49 for i in range(SEQ_LEN)]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(range(SEQ_LEN), mean_profile, color="#4c72b0")
    for box, name in ((BOX_35, "-35 box"), (BOX_10, "-10 box")):
        ax.axvspan(box[0] - 0.5, box[-1] + 0.5, color="#dd8452", alpha=0.25, label=name)
    ax.set_xticks(range(0, SEQ_LEN, 5), [str(pos[i]) for i in range(0, SEQ_LEN, 5)])
    ax.set_xlabel("position relative to transcription start")
    ax.set_ylabel("mean attribution share")
    ax.set_title(f"Held-out E. coli promoters, {args.seeds} seeds")
    ax.legend()
    fig.tight_layout()
    png_tmp = args.out / "saliency.tmp.png"
    fig.savefig(png_tmp, dpi=160)
    # Publish both artifacts only once both were written, so they always describe the same run.
    png_tmp.replace(args.out / "saliency.png")
    json_tmp.replace(args.out / "saliency.json")


if __name__ == "__main__":
    main()
