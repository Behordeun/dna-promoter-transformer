"""Load the human non-TATA promoter dataset (genomic-benchmarks).

Real human promoter classification: 36,131 sequences of 251 bp, split by the
dataset authors into 27,097 train and 9,034 test. Two classes, positive =
promoter. Source: Grešová et al. (2023), "Genomic benchmarks: a collection of
datasets for genomic sequence classification", BMC Genomic Data 24:25.

This is the genome-scale task; src/data.py keeps the small E. coli set as a
fast sanity check. First run downloads ~and caches under the package's data
directory.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

BASES = "ACGT"
BASE_TO_IDX = {b: i for i, b in enumerate(BASES)}
# N and other ambiguous codes map to a dedicated pad/unknown id.
UNK_IDX = len(BASES)
VOCAB_SIZE = len(BASES) + 1
SEQ_LEN = 251
DATASET = "human_nontata_promoters"
# Official file counts per split; used to detect an interrupted download.
EXPECTED_FILES = {"train": 27097, "test": 9034}


def _encode(seq: str) -> list[int]:
    return [BASE_TO_IDX.get(b, UNK_IDX) for b in seq.upper()]


def _is_complete(path: Path) -> bool:
    """True if every split folder holds the expected number of sequence files."""
    return all(
        sum(1 for _ in (path / split).glob("*/*.txt")) == n
        for split, n in EXPECTED_FILES.items()
    )


@functools.cache
def _dataset_path() -> Path:
    """Return the dataset folder, downloading it only if it is not on disk.

    genomic-benchmarks deletes and re-downloads the dataset on every
    ``download_dataset`` call, so a multi-seed run made one network request per
    seed and split and failed on any transient server error.
    """
    from genomic_benchmarks.loc2seq import download_dataset
    from genomic_benchmarks.loc2seq.loc2seq import CACHE_PATH

    local = Path(CACHE_PATH) / DATASET
    if _is_complete(local):
        return local
    return Path(download_dataset(DATASET, version=0))


def _load_split(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    base = _dataset_path() / split
    seqs: list[list[int]] = []
    labels: list[int] = []
    for label, cls in enumerate(sorted(p.name for p in base.iterdir() if p.is_dir())):
        for f in (base / cls).glob("*.txt"):
            seq = f.read_text().strip()
            if len(seq) != SEQ_LEN:
                continue
            seqs.append(_encode(seq))
            labels.append(label)
    return (
        torch.tensor(seqs, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


@functools.cache
def load_human_promoters() -> tuple[
    tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
]:
    """Return ((x_train, y_train), (x_test, y_test)) using the official split.

    Cached per process: callers index into the tensors (which copies) and must
    not modify them in place.
    """
    return _load_split("train"), _load_split("test")
