# DNA promoter transformer

A convolution-plus-transformer classifier for DNA promoter recognition. It runs on two real datasets: the classic E. coli promoter set and a genome-scale human non-TATA promoter set. The convolution stem detects short local motifs and hands those features to a transformer encoder, which classifies from a CLS token. Promoter signals are short boxes (-10, -35), so the conv gives the model the right local prior and makes even the ~100-example E. coli set learnable.

## Results

E. coli promoters (UCI, 106 sequences), 10-fold stratified cross-validation, every sequence held out once:

| Method | Errors / 106 |
| --- | --- |
| KBANN (Towell et al. 1990) | 4 |
| this model (conv + transformer) | 7 |
| standard backprop (1990) | 8 |
| nearest neighbour (k=3) | 13 |
| ID3 | 19 |

The 7/106 figure is deterministic at the default seed (`make ecoli` reproduces it), but it is a favourable seed: see the multi-seed table below.

Human non-TATA promoters (genomic-benchmarks, 36,131 sequences), trained on the Apple MPS GPU, evaluated on the authors' held-out test split of 9,034 sequences:

| Metric | Value |
| --- | --- |
| Accuracy | 0.885 |
| Precision | 0.927 |
| Recall | 0.855 |
| F1 | 0.890 |

These are the numbers in `checkpoints/metrics.json` from the run that produced the checkpoint: a single training run with early stopping on a validation slice.

## Baselines, ablations and seeds

`python -m src.benchmark ecoli` (or `human`) runs every method under the same protocol as above (same 10-fold CV on E. coli; on the human set the official test split, with every method training on the same 90% slice and the remaining 10% used for early stopping). Mean ± SD over seeds; the plain CNN is a 2-layer convolution with global max pooling and no attention, and the k-mer model is logistic regression on normalised k-mer counts (k=3 for E. coli, k=5 for human).

E. coli, errors out of 106 in 10-fold CV, 5 seeds (seed changes the fold split and the initialisation):

| Method | Errors / 106 |
| --- | --- |
| plain CNN (no attention) | 5.0 ± 2.2 |
| conv + transformer (this model) | 9.6 ± 2.1 (7 at the default seed 42) |
| k-mer logistic regression | 14.6 ± 0.9 |
| transformer **without** the conv stem | 30.4 ± 1.8 |

Human non-TATA promoters, official test split:

| Method | Accuracy | Seeds | Where it ran |
| --- | --- | --- | --- |
| plain CNN | 0.904 ± 0.002 | 5 | Apple MPS |
| conv + transformer | 0.883 ± 0.005 | 5 | Apple MPS |
| k-mer logistic regression | 0.820 ± 0.007 | 5 | CPU |
| transformer **without** the conv stem | 0.801 ± 0.059 | 3 | Apple MPS |

The 0.885 in the table at the top is the saved checkpoint's single run; the five-seed mean is 0.883 ± 0.005. SD is the sample SD over seeds. The CNN and the two transformers ran on Apple MPS and k-mer on CPU. A CPU run of the CNN gave 0.905 ± 0.003 over the same five seeds, so the device does not change the picture. MPS is not fully deterministic: the transformer reproduced exactly when rerun, but one CNN seed scored 0.880 on one MPS run and 0.906 on another, so single runs can move by a few points and the means over seeds are the numbers to trust.

What this shows, plainly:

- The conv stem matters on both datasets. On E. coli, removing it costs about 20 extra errors. On the human set it costs about 8 points of accuracy and makes training less stable: one of three seeds reached only 0.733 against 0.836 and 0.835 for the others.
- Attention does not help on either dataset here. On E. coli the plain CNN makes fewer errors over matched seeds (5.0 vs 9.6). On the human set, run on the same device, the CNN beats the transformer in all five matched seeds, by 2.1, 1.4, 2.5, 1.7 and 2.8 points (mean 2.1). With five seeds this is consistent but still a small-sample result, and both models used hyperparameters chosen by hand, not tuned for each model. The transformer is kept because it is the model under study, not because it wins.
- The 7/106 headline is the best of the five seeds; the honest summary is 9.6 ± 2.1. Hyperparameters were set by hand on this CV, so even this number is mildly optimistic.

### Where does it look?

`python -m src.saliency` attributes held-out E. coli promoters by gradient x input and compares the share of attribution that falls in the approximate -35 and -10 windows with what a flat profile would give (12/57 = 21%). Result over 5 seeds: 20.6-21.7%, i.e. about the same as flat. By this measure the model does **not** concentrate on the classical boxes, so no claim of motif recovery is made. The profile (`results/saliency.png`) rises mildly around -10 and at the far upstream end (-47 to -40) and dips inside the -35 window, but the box windows as a whole carry at most a small excess over a flat profile (mean 21.3% against 21.05% expected, inside the seed-to-seed range).

## Datasets

- E. coli promoters: Harley, Reynolds & Noordewier (1987), UCI Machine Learning Repository, DOI 10.24432/C5S01D, CC BY 4.0. Downloaded by `make data`.
- Human non-TATA promoters: Grešová et al. (2023), "Genomic benchmarks: a collection of datasets for genomic sequence classification", BMC Genomic Data 24:25. Fetched by the `genomic-benchmarks` package, no account needed.

## Run it

```
make setup     # venv + install
make data      # download the E. coli set
make ecoli     # 10-fold cross-validation on E. coli
make human     # train on the human set (uses the GPU if present)
make test      # test suite
make bench     # E. coli baselines, ablations, multi-seed, plus the saliency check
make bench-human  # the same for the human set (slow on CPU)
make lint      # ruff + mypy
```

`make human` picks the device automatically: Apple MPS first, then CUDA, then CPU. On an M3 Pro the human run finishes in a few minutes.

### Predict on a new sequence

Once you have a checkpoint from `make human`:

```
.venv/bin/python -m src.predict --checkpoint checkpoints/human.pt "ACGT...251bp..."
```

It prints the predicted class and the promoter probability.

## Layout

```
src/data.py          E. coli loader
src/data_human.py    human dataset loader
src/model.py         conv + transformer classifier
src/train.py         E. coli cross-validation
src/train_human.py   human training on GPU, saves a checkpoint
src/predict.py       classify a new sequence from a checkpoint
src/device.py        MPS / CUDA / CPU selection
tests/               data, model and evaluation tests
```
