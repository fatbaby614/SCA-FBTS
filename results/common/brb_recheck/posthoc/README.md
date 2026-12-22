# Post hoc sensitivity analyses

Run `python code/check_brb_posthoc.py` from the repository root with NumPy and
pandas. This checks the fold means, differences, matched scores, paired intervals
and pooled confusion counts without EEG files or model fitting. It also uses the
existing band and channel predictions to repeat the influence checks in the
main text. Those checks exclude each person's test scores in turn, retaining
the original training fits and giving the five recomputed fold scores equal weight.

## Table S12. Segmentation before smoothing

The three primary configurations use two Sleep-EDF, six ISRUC-Sleep and two
DREAMS derivations. Each uses the same raw probabilities across decision rules.
`historical` smooths the concatenated test fold. `record` restarts when the
participant or recording changes. `continuous` also requires successive
onsets exactly 30 seconds apart. The centred three-point window repeats segment
endpoints. Any unsmoothed N1 decision takes precedence.

- `continuity_folds.csv` gives the individual folds. `continuity_summary.csv`
  distinguishes equal fold means (panel A), equal participant means and pooled epochs.
- In `continuity_contrasts.csv` (panel B), the difference is current minus previous.
  The contrasts record, gap and union refer to record minus historical, continuous
  minus record, and continuous minus historical, respectively. Exposed counts
  distinct epochs immediately adjacent to the relevant boundaries. A single epoch
  can border two gaps. The contrasts overlap.
- There were 109 internal gaps across 41 of 135 Sleep-EDF recordings, none in 39
  ISRUC-Sleep recordings and 17 across nine of 27 DREAMS recordings. Onset and
  label checks require the original scoring files. Individual grid times and
  unfiltered probabilities are omitted from this release.

## Table S13. Same two target inputs

The 39-person cross-validation retained the original participant folds. Participant
8 lacked the required F3 derivation. Subjects 1–19 excluding 8 form the original
18-person transfer subset (16,248 epochs). Both test conditions used F3 followed by
O1. The source used Fpz-Cz and Pz-Oz. Matching target inputs leaves differences in
source montage, reference, scoring, cohort and sample size.

- `matched_folds.csv` reports full held-out ISRUC fold scores **before** subsetting.
  The number of transfer participants in each fold is 1, 3, 4, 6 and 4.
- `paired_scores.csv` contains two pairs of scores per participant and model, with
  identifiers omitted. Rows retain the order used for the paired resampling.
  `matched_contrasts.csv` reports within minus frozen differences. The descriptive
  percentile intervals use 10,000 paired participant resamples (NumPy default RNG,
  seed 12345), conditional on the fitted models. Participant macro-F1 averages
  over stages present in the reference or predictions.
- `matched_summary.csv` distinguishes participant means and pooled scores.
  `matched_confusion.csv` gives the pooled counts with reference stages as rows.
  `within_F3O1_record_reset` applies an additional reset check on the within-database
  SCA-FBTS predictions only. The archived frozen predictions remain unchanged.

The model keys sca, rf and deep denote SCA-FBTS, handcrafted features with RF and
the DeepSleepNet-inspired CNN. Scores are percentages and differences are percentage
points except for kappa, which is unscaled. Stage F1 means omit undefined scores.
Accuracy and macro-F1 differences use values before display rounding.

## Refit with the provider data

Use the original database directory names below a common DATA folder as listed in
the project README. Use Python 3.13 with the experiment versions (NumPy 2.2.6,
SciPy 1.16.3, scikit-learn 1.7.2, pyRiemann 0.12, PyTorch 2.10.0, Braindecode 1.3.2).
The deep run needs CUDA. Training on other hardware can change neural network
predictions. Use a new RUN directory for each analysis. Run from the repository root.

```bash
export PYTHONPATH="$PWD/code"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
python code/prepare_brb_continuity_grid.py --out "$RUN" --data-root "$DATA"
python code/run_brb_continuity_probabilities.py --out "$RUN" --data-root "$DATA" --db sleep_edf --cache 8192 --jobs 5
python code/run_brb_continuity_probabilities.py --out "$RUN" --data-root "$DATA" --db dreams isruc --cache 1800 --jobs 1
python code/run_brb_matched_montage.py --out "$RUN" --data-root "$DATA" --models deep --jobs 5
python code/run_brb_matched_montage.py --out "$RUN" --data-root "$DATA" --models rf sca --jobs 1
python code/summarize_brb_followup.py --raw "$RUN" --out "$RUN/summary"
python code/check_brb_posthoc.py --summary "$RUN/summary" --tables "$RUN/public"
```

The Sleep-EDF run used the existing per-epoch OAS cache. Without that cache the
script computes covariances from the provider data. Each fold must reproduce the
historical labels exactly before release. For matched SCA-FBTS the optional
`accelerate_brb_matched_sca.py` worker verified fold 0 against the direct model
(maximum absolute probability difference zero) and supplied folds 4, 3 and 2 using
cached per-epoch covariances. The direct command alone runs all folds.
Training-dependent transformations are fitted separately in every training fold.
The local summary includes individual predictions, so only the filtered export
belongs in this release.
