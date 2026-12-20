# EN-NBCF

Code for the article *EN-NBCF: Expected-value neighborhood naïve Bayes collaborative
filtering with improved triangle and rating-preference similarity measures for rating
prediction* (MethodsX).

EN-NBCF extends naïve Bayes collaborative filtering (NBCF) and neighborhood NBCF (N-NBCF)
in two ways:

- the neighbors are chosen with ITR or IPWR, two similarity measures designed for sparse data,
  where users share few ratings;
- the rating is predicted as the expected value of the posterior instead of the most
  probable class.

## Files

![How the code runs](docs/pipeline.png)

```
ennbcf/data.py          reading u.data and the cross-validation splits
ennbcf/similarity.py    PCC, ACos, ITR and IPWR (Step 2)
ennbcf/model.py         priors, likelihoods, UB / IB / Hybrid posteriors, prediction rules
ennbcf/evaluate.py      MAE and RMSE of every configuration on a set of ratings
run_experiments.py      the five-fold cross-validation (Method validation section)
make_tables.py          Tables 5 and 6 and the paired t-tests
make_figure.py          Fig. 2 (RMSE over the K^User x K^Item grid)
export_splits.py        how splits/ml100k_folds.csv was made
splits/ml100k_folds.csv the exact folds used in the article
tests/test_reference.py compares the matrix code with simple loops
docs/                   the two diagrams shown in this README
results/                the validation outputs reported in the article
LICENSE                 MIT license
```

## Setup

Python 3.9 or later. Get the code and install the packages:

```
git clone https://github.com/nifada/EN-NBCF.git
cd EN-NBCF
pip install -r requirements.txt
```

(Or use Code → Download ZIP on GitHub, unzip it, and open a terminal in that folder.)

Download MovieLens-100K from https://grouplens.org/datasets/movielens/100k/ and unzip it so
that `data/ml-100k/u.data` exists. The data are not included here, following the MovieLens
license.

## Running

Run these commands from the repository folder:

```
python tests/test_reference.py                                             # a few seconds
python run_experiments.py --data data/ml-100k/u.data --out results_check   # about 3 minutes
python make_tables.py --res results_check
python make_figure.py --res results_check
```

`run_experiments.py` saves one file per fold (`fold1.npz` ... `fold5.npz`) with the MAE and
RMSE of every measure, K and rule, on the validation and on the test ratings, and
`info.json` with the settings. `make_tables.py` prints Tables 5 and 6 and the paired
t-tests and saves them in `tables.md`. `make_figure.py` saves Fig. 2 as
`fig2_heatmap_rmse.png` and `.pdf`. No GPU is needed.

## Reproducing the validation outputs

`results/` holds the validation outputs reported in the article. Writing the new run to
`results_check/` keeps them, so the two can be compared:

```
python -c "import numpy as np; print(max(abs(np.load(f'results/fold{k}.npz')[n] - np.load(f'results_check/fold{k}.npz')[n]).max() for k in range(1, 6) for n in np.load(f'results/fold{k}.npz').files))"
```

The printed value should be below 1e-4, and `results_check/tables.md` should be identical
to `results/tables.md`. The splits are fixed in `splits/ml100k_folds.csv`, so no other
randomness is involved.

On a different machine, a few per-fold values may differ below 1e-4, because similarities
and log-likelihoods are stored as float32 and the order of floating-point additions
depends on the processor. The chosen K and all values in Tables 5 and 6 are unaffected
(checked on Google Colab).

### Google Colab

The same steps run in Google Colab. Start each shell command with `!` and use
`%cd EN-NBCF` instead of `cd EN-NBCF`. To get the data:

```
!curl -L -o ml-100k.zip https://files.grouplens.org/datasets/movielens/ml-100k.zip
!mkdir -p data && unzip -o -q ml-100k.zip -d data
```

If the download fails, download `ml-100k.zip` on your computer and upload it with
`from google.colab import files; files.upload()`.

## Settings

- Laplace smoothing α = 0.01; rating classes 1–5.
- Probabilities are kept as logarithms, so long products do not underflow to 0.
- Five-fold cross-validation (seed 42). `splits/ml100k_folds.csv` gives, for every line of
  `u.data`, its test fold and whether it is a validation rating in each fold. It holds line
  numbers only, no ratings.

  ![Cross-validation splits](docs/splits.png)

- In each fold, 10% of the training part is used as a validation set. K is chosen on the
  validation-set RMSE from {1, 2, 3, 5, 10, 20, 30, 40, 50, 75, 100, 150, all}: K^Item for UB, K^User for IB,
  and (K^User, K^Item) jointly for Hybrid. The model is then refitted on the whole training
  part and tested. K = all is the original NBCF.
- Neighbors are the K most similar candidates (ties go to the lower index). A similarity that
  cannot be computed is 0. Means and standard deviations use the training data only.
- ITR treats an unrated entry as 0 (Iftikhar et al., 2020). IPWR uses β = γ = 0.5
  (Ayub et al., 2019).
- On a tie, the maximum posterior rule picks the lower rating.

## Recommended settings

As in the Parameter settings subsection of the article: use the Hybrid variant with ITR or
IPWR, start from K^User = K^Item = 10, and tune both sizes on a validation set drawn from
the training ratings, never on the test ratings. PCC and ACos need larger user
neighborhoods, about 40–50 users.

## How to cite

If you use this code, please cite:

N. Ifada, O. Aliansyah, D.P. Rahardika,  F.A. Mufarroha, A. Kurniawati, S. Wahyuni, D.A. Dewi, I.A. Siradjuddin, EN-NBCF: Expected-value neighborhood naïve Bayes collaborative filtering with
improved triangle and rating-preference similarity measures for rating prediction,
MethodsX (submitted).

## License

MIT License, see `LICENSE`. The MovieLens-100K data are not part of this repository and
follow their own license.

## References

- P. Valdiviezo-Diaz, F. Ortega, E. Cobos, R. Lara-Cabrera, A collaborative filtering
  approach based on naïve Bayes classifier, IEEE Access 7 (2019) 108581–108592.
- D.P. Rahardika, O. Aliansyah, R. Widjoyo, N. Ifada, Investigating the integration of
  neighbourhood-based method into naïve Bayes collaborative filtering in movie
  recommendation, CENIM 2026, in press.
- A. Iftikhar, M.A. Ghazanfar, M. Ayub, Z. Mehmood, M. Maqsood, An improved product
  recommendation method for collaborative filtering, IEEE Access 8 (2020) 123841–123857.
- M. Ayub et al., Modeling user rating preference behavior to improve the performance of the
  collaborative filtering based recommender systems, PLOS ONE 14 (2019) e0220129.
