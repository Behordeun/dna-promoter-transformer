"""Tests: real data parses correctly, model wiring, and CV clears baselines."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data import SEQ_LEN, encode, load_promoters
from src.model import Config, PromoterTransformer, load_checkpoint, save_checkpoint
from src.predict import predict
from src.train import _stratified_folds, cross_validate


def test_encode_maps_lowercase_bases() -> None:
    assert encode("acgt") == [0, 1, 2, 3]


def test_dataset_is_the_real_balanced_106() -> None:
    x, y = load_promoters()
    assert x.shape == (106, SEQ_LEN)
    assert y.shape == (106,)
    assert int(y.sum().item()) == 53  # 53 promoters, 53 non-promoters


def test_folds_are_stratified_and_cover_every_sample() -> None:
    _, y = load_promoters()
    rng = torch.Generator().manual_seed(0)
    folds = _stratified_folds(y, k=10, rng=rng)
    covered = torch.cat(folds).sort().values
    assert covered.tolist() == list(range(106))
    # Each fold holds both classes.
    for f in folds:
        assert 0 < int(y[f].sum().item()) < f.numel()


def test_forward_returns_two_logits() -> None:
    cfg = Config()
    model = PromoterTransformer(cfg)
    x = torch.randint(0, 4, (8, SEQ_LEN))
    assert model(x).shape == (8, 2)


def test_conv_stem_preserves_length_across_kernels() -> None:
    # The pos_embed sizing must stay correct no matter the seq_len; same-padding
    # guarantees the transformer input is seq_len + 1 by construction.
    for seq_len in (57, 100, 251):
        cfg = Config(seq_len=seq_len, vocab_size=4)
        model = PromoterTransformer(cfg)
        x = torch.randint(0, 4, (2, seq_len))
        assert model(x).shape == (2, 2)


def test_checkpoint_round_trip_predicts_same(tmp_path) -> None:
    torch.manual_seed(0)
    cfg = Config()  # fast E. coli config, no download
    model = PromoterTransformer(cfg)
    model.eval()
    ckpt = tmp_path / "m.pt"
    save_checkpoint(model, cfg, ckpt)

    reloaded, reloaded_cfg = load_checkpoint(ckpt)
    assert reloaded_cfg.seq_len == cfg.seq_len
    assert reloaded_cfg.vocab_size == cfg.vocab_size

    seq = "a" * cfg.seq_len
    label, prob = predict(ckpt, seq)
    assert label in (0, 1)
    assert 0.0 <= prob <= 1.0

    # The reloaded model must produce identical logits to the original, and
    # predict's output must be exactly what those reloaded logits imply, so a
    # predict that regressed to a constant pair would fail here.
    x = torch.tensor([encode(seq)], dtype=torch.long)
    with torch.no_grad():
        original_logits = model(x)
        reloaded_logits = reloaded(x)
        assert torch.allclose(original_logits, reloaded_logits, atol=1e-6)
        expected_probs = torch.softmax(reloaded_logits, dim=1)[0]
    assert label == int(expected_probs.argmax())
    assert prob == pytest.approx(float(expected_probs[1]), abs=1e-6)


def test_cross_validation_beats_naive_baselines() -> None:
    # Use the real default config and 10-fold protocol. The run is seeded
    # (seed=42) so it is deterministic: this machine reproduces 7/106. The
    # lower bound keeps the published result honest, catching a regression that
    # would still clear ID3 but no longer match the README. A couple of errors
    # of headroom absorbs float ordering differences across platforms without
    # letting a real regression through.
    cfg = Config()
    errors, total, _ = cross_validate(cfg, k=10)
    assert total == 106
    assert errors <= 9, (
        f"expected at most 9 errors (README reports 7/106), got {errors}; "
        "a higher count means the result no longer matches the documented one"
    )


def test_noconv_ablation_has_no_conv_and_still_runs() -> None:
    cfg = Config(use_conv=False)
    model = PromoterTransformer(cfg)
    assert model.conv is None
    assert model(torch.randint(0, 4, (3, SEQ_LEN))).shape == (3, 2)


def test_cnn_baseline_forward_shape() -> None:
    from src.model import MotifCNN

    assert MotifCNN(Config())(torch.randint(0, 4, (5, SEQ_LEN))).shape == (5, 2)


def test_kmer_features_count_exact_kmers_and_skip_unknowns() -> None:
    from src.benchmark import kmer_features

    x = torch.tensor([[0, 1, 2, 3, 4, 0, 1]])  # token 4 = unknown
    f = kmer_features(x, 2)[0]
    # Windows (3,4) and (4,0) touch the unknown base and are skipped, leaving
    # AC twice, CG once and GT once out of four counted windows.
    expected = np.zeros(16, dtype=np.float32)
    expected[0 * 4 + 1] = 0.5
    expected[1 * 4 + 2] = 0.25
    expected[2 * 4 + 3] = 0.25
    assert np.allclose(f, expected)


def test_saliency_is_nonnegative_and_responds_to_the_input() -> None:
    from src.saliency import attribution

    torch.manual_seed(0)
    model = PromoterTransformer(Config())
    a = attribution(model, torch.randint(0, 4, (4, SEQ_LEN)))
    assert a.shape == (4, SEQ_LEN)
    assert (a >= 0).all()
    assert float(a.sum()) > 0.0  # a no-op attribution would be all zeros
    b = attribution(model, torch.randint(0, 4, (4, SEQ_LEN)))
    assert not np.allclose(a, b)


def test_split_indices_are_disjoint_complete_and_seeded() -> None:
    from src.train_human import split_indices

    tr, va = split_indices(100, seed=3)
    assert len(va) == 10 and len(tr) == 90
    assert set(tr.tolist()).isdisjoint(va.tolist())
    assert sorted([*tr.tolist(), *va.tolist()]) == list(range(100))
    assert split_indices(100, seed=3)[0].tolist() == tr.tolist()


def _fake_human_dataset(root, n_per_class=1):
    from src import data_human

    for split in ("train", "test"):
        for cls in ("negative", "positive"):
            d = root / data_human.DATASET / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_class):
                (d / f"{i}.txt").write_text("A" * data_human.SEQ_LEN)


def _patch_human_cache(monkeypatch, cache_root, downloader):
    import genomic_benchmarks.loc2seq as l2s
    import genomic_benchmarks.loc2seq.loc2seq as l2s_mod

    from src import data_human

    monkeypatch.setattr(l2s, "download_dataset", downloader)
    monkeypatch.setattr(l2s_mod, "CACHE_PATH", str(cache_root))
    monkeypatch.setattr(data_human, "EXPECTED_FILES", {"train": 2, "test": 2})
    data_human._dataset_path.cache_clear()
    data_human.load_human_promoters.cache_clear()


def test_human_loader_cold_cache_downloads_exactly_once(tmp_path, monkeypatch):
    """With no local copy, the first load downloads and later loads reuse it."""
    from src import data_human

    calls = {"n": 0}

    def fake_download(*a, **k):
        calls["n"] += 1
        _fake_human_dataset(tmp_path)
        return tmp_path / data_human.DATASET

    _patch_human_cache(monkeypatch, tmp_path, fake_download)
    (x1, _), _ = data_human.load_human_promoters()
    data_human._dataset_path.cache_clear()  # force a fresh on-disk lookup
    data_human.load_human_promoters.cache_clear()
    (x2, _), _ = data_human.load_human_promoters()
    assert calls["n"] == 1 and x1.shape == x2.shape
    assert x1.shape[1] == data_human.SEQ_LEN
    data_human._dataset_path.cache_clear()
    data_human.load_human_promoters.cache_clear()


def test_human_loader_warm_cache_never_downloads(tmp_path, monkeypatch):
    from src import data_human

    _fake_human_dataset(tmp_path)
    calls = {"n": 0}

    def fake_download(*a, **k):
        calls["n"] += 1
        return tmp_path / data_human.DATASET

    _patch_human_cache(monkeypatch, tmp_path, fake_download)
    (x1, _), _ = data_human.load_human_promoters()
    (x2, _), _ = data_human.load_human_promoters()
    assert calls["n"] == 0 and x1 is x2
    data_human._dataset_path.cache_clear()
    data_human.load_human_promoters.cache_clear()


def test_human_loader_redownloads_incomplete_cache(tmp_path, monkeypatch):
    """A truncated cache (interrupted download) must be replaced, not trained on."""
    from src import data_human

    _fake_human_dataset(tmp_path)
    (tmp_path / data_human.DATASET / "train" / "positive" / "0.txt").unlink()
    calls = {"n": 0}

    def fake_download(*a, **k):
        calls["n"] += 1
        _fake_human_dataset(tmp_path)
        return tmp_path / data_human.DATASET

    _patch_human_cache(monkeypatch, tmp_path, fake_download)
    (x, _), _ = data_human.load_human_promoters()
    assert calls["n"] == 1 and x.shape[0] == 2
    data_human._dataset_path.cache_clear()
    data_human.load_human_promoters.cache_clear()
