# SCA-FBTS

**Spatial Covariance-based Adaptive Filter-Bank Tangent Space classification for automatic sleep staging from low-channel EEG.**

SCA-FBTS is a deliberately lightweight and fully specified framework for 5-class sleep staging
(Wake, N1, N2, N3, REM). It is assembled from standard, well-understood components — a fixed
filter bank, OAS-shrunk spatial covariance matrices, affine-invariant tangent-space embeddings,
ANOVA feature selection, an RBF-kernel SVM and an N1-aware temporal smoothing stage — and is
designed for the low-channel, portable-EEG regime rather than for state-of-the-art accuracy on
large montages.

This repository contains the EEG classification pipeline, evaluation code for three public
databases, figure scripts and selected derived results. See the [post hoc checks](results/common/brb_recheck/posthoc/README.md) for the two sensitivity analyses.

---

## Method overview

Each 30-s epoch of multichannel EEG is processed in five stages:

1. **Fixed filter bank** — the signal is decomposed into `K = 8` contiguous, non-adaptive
   sub-bands between 0.5 and 30 Hz (delta 0.5–4, low theta 4–6, high theta 6–8, low alpha 8–10,
   high alpha 10–12, sigma 12–14, low beta 14–20, high beta 20–30 Hz). Each band is extracted
   with a 4th-order Butterworth band-pass filter applied forward and backward (zero-phase).
2. **Per-band covariance** — the epoch-wise temporal mean is removed and a spatial covariance
   matrix is estimated per band and per epoch, regularised by Oracle Approximating Shrinkage
   (OAS) to guarantee positive definiteness.
3. **Tangent-space mapping** — each covariance matrix is mapped to the tangent space of the SPD
   manifold at the band-specific Fréchet mean of the **training folds** under the affine-invariant
   Riemannian metric. The vectorised band-wise representations are concatenated into a single
   feature vector (24 features at `C = 2` channels, 168 at `C = 6`).
4. **Feature selection and classification** — ANOVA F-score selection retains
   `min(100, dim)` features; an RBF-kernel SVM with class-balanced weights outputs
   Platt-calibrated posterior probabilities.
5. **N1-aware smoothing** — a non-causal centred moving average (`w = 3` epochs) smooths the
   hypnogram, except that epochs tentatively scored as the minority stage N1 keep their
   unsmoothed posterior.

All reference points, standardisation statistics and model parameters are fitted on training-fold
data only. Hyperparameters are fixed in advance and never tuned on a test fold.
The adaptive step preserves initial N1 decisions during smoothing. All eight passbands
remain fixed throughout the main comparison.

For the main benchmark, [evaluate_sleep.py](code/evaluate_sleep.py) uses the
`SCA-FBTS` key in [get_algorithm](code/algorithms_collection.py) to construct
`FilterBankTangentSpace` with N1-aware smoothing and a three-epoch window.
[sca_fbts.py](code/sca_fbts.py) provides a standalone implementation.
Both classes use the eight bands listed above by default. To change the filter bank,
supply explicit `freq_bands` pairs in Hz. The legacy `n_bands` argument is accepted
for compatibility. The instance reports the number of pairs actually used.

---

## Repository structure

```
code/                            experiments, analyses and figure/table generators
  sca_fbts.py                      standalone SCA-FBTS implementation
  algorithms_collection.py         benchmark implementation of SCA-FBTS and the baselines
  data_loader_sleep.py             Sleep-EDF / ISRUC / DREAMS loading and epoching
  evaluate_sleep.py                single-dataset evaluation with subject-wise cross-validation
  run_all_experiments.py           orchestrator for the full 19-step pipeline
  run_full_experiment_tmux.sh      Linux launcher (tmux-friendly, writes date-stamped logs)
  run_fbts_ablation.py             component ablation of SCA-FBTS
  run_noise_robustness_experiment.py  additive-noise robustness study (controlled SNR)
  run_sleep_channel_ablation.py    channel ablation on Sleep-EDF
  run_channel_importance_analysis.py, run_band_contribution_analysis.py
  run_parameter_sensitivity.py     number of bands / tangent dimensionality / window length
  run_causal_smoothing_ablation.py causal vs. non-causal smoothing
  run_cross_dataset.py             independent-database evaluation
  generate_*.py                    tables, hypnograms, t-SNE, efficiency and training-time figures
  visualization.py                 shared plotting utilities
  config/                          dataset, algorithm and experiment configuration
results/                         all outputs (never hand-edited)
  sleep_edf/  isruc/  dreams/      per-database evaluation summaries (CSV)
  common/                          shared tables and figures (CSV, .tex, PNG)
  logs/                            per-run logs
data/                            placeholder only — datasets are not redistributed here
requirements.txt                 pinned runtime dependencies
```

---

## Getting started

Python 3.10–3.13 is supported.

```bash
git clone https://github.com/fatbaby614/SCA-FBTS.git
cd SCA-FBTS
pip install -r requirements.txt
```

The deep baselines require PyTorch. On a CUDA machine, install a matching build first:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Quick sanity check before running anything heavy:

```bash
python code/check_imports.py
python code/run_all_experiments.py --quick      # small-sample smoke test of every step
```

---

## Datasets

The three databases are **not** redistributed in this repository. Download them from their
original sources and pass the root directories on the command line.

| Database | Used here | Source |
|---|---|---|
| Sleep-EDF Expanded v1.0.0 (Sleep Cassette) | 135 recordings / 72 subjects, Fpz-Cz + Pz-Oz @ 100 Hz | PhysioNet, DOI [10.13026/C2X676](https://doi.org/10.13026/C2X676) |
| ISRUC-Sleep | 40 requested, 39 analysed (6 EEG channels at 200 Hz), 18 in the transfer subset (F3 and O1) | DOI [10.1016/j.cmpb.2015.10.013](https://doi.org/10.1016/j.cmpb.2015.10.013) |
| DREAMS Patients | 27 recordings, 2 channels, 5-s labels aggregated to 30-s epochs | Zenodo, DOI [10.5281/zenodo.2650142](https://doi.org/10.5281/zenodo.2650142) |

Path arguments used by the pipeline:

```
--sleep-edf-path  /path/to/sleep-edf-database-expanded-1.0.0
--isruc-path      /path/to/ISRUC-SLEEP
--dreams-path     /path/to/DREAMS/DatabasePatients
```

---

## Usage

### Full pipeline

The original 19-step workflow runs on Linux. The manuscript also uses the separate
five-seed, figure and post hoc analyses described below.

```bash
cd code
chmod +x run_full_experiment_tmux.sh
./run_full_experiment_tmux.sh
```

It runs in the foreground; launch it inside tmux (`tmux new -s sleep_run`) to survive an SSH
disconnect. The equivalent explicit command is:

```bash
python code/run_all_experiments.py \
    --output-dir results \
    --sleep-edf-path /path/to/sleep-edf-database-expanded-1.0.0 \
    --isruc-path     /path/to/ISRUC-SLEEP \
    --dreams-path    /path/to/DREAMS/DatabasePatients \
    --continue-on-error
```

`--continue-on-error` keeps the remaining steps running if one step fails; `--quick` runs every
step on a small sample. Individual steps can be re-run in isolation:

```bash
python code/run_all_experiments.py --step 5      # step 5 of 19, e.g. the noise study
```

### Single-dataset evaluation

```bash
python code/evaluate_sleep.py \
    --dataset sleep_edf \
    --data-path /path/to/sleep-edf-database-expanded-1.0.0 \
    --algorithms SCA-FBTS TinySleepNet DeepSleepNet SSC-SleepNet \
                 HandcraftedFeatures+RF RiemannTangentSpace MDM \
    --cv-mode subject \
    --output-dir results/sleep_edf
```

Useful options: `--dataset {dummy,sleep_edf,isruc,dreams,combined}`, `--subjects 0~9`,
`--recording 1 2`, `--select-channels`, `--select-n-channels N`, `--tsne`, `--epochs 300`,
`--check-gpu`.

### Regenerating a single figure or table

Every artifact in `results/` is produced by a standalone script, for example:

```bash
python code/generate_efficiency_vs_accuracy.py \
    --csv results/common/fig_efficiency_input_sleepedf_20261202.csv \
    --output results/common
```

The direct inputs of every manuscript figure (Figures 2, 4, 5, 7, 8, 9)
are committed under `results/`; if a script in `code/` reports a missing
file, check `results/common/brb_recheck/revision3/input_inventory_85821a1.csv`,
which lists each required input and its path.

---

## Evaluation protocol

- **Subject-wise 5-fold cross-validation** (`GroupKFold`); all epochs of a recording always stay
  in the same fold, so no subject appears in both training and test data.
- **The subject is the independent statistical unit** for every reported test.
- Per-subject **Wilcoxon signed-rank** tests with Bonferroni correction
  (α = 0.05/6 ≈ 0.0083 for the six paired comparisons) and a **Friedman** test across the
  seven algorithms.
- Reference points, feature-selection statistics, class weights and calibration are all fitted
  inside the training folds; the main runs use a fixed seed of 42. On Sleep-EDF the deep
  baselines are additionally trained with five seeds (42–46); the ISRUC and DREAMS runs use
  seed 42 only.

## Compared algorithms

| Algorithm | Family | Notes |
|---|---|---|
| **SCA-FBTS** | proposed | filter bank + per-band tangent space + class-balanced SVM + N1-aware smoothing |
| Riemannian TS | classical | single broadband OAS covariance + tangent space + SVM (no filter bank, no smoothing) |
| MDM | classical | OAS covariances classified by minimum distance to Fréchet class means |
| Handcrafted + RF | classical | time-domain statistics and relative band powers + random forest (300 trees) |
| TinySleepNet | deep | re-implementation of the CNN stage, without the LSTM layer |
| DeepSleepNet | deep | re-implementation of the dual-branch CNN encoder, without the bi-LSTM layer |
| SSC-SleepNet | deep | compact CNN–Transformer baseline implemented here; no published counterpart |

**Implementation notes.** The two CNN baselines implement the convolutional stages of
TinySleepNet and DeepSleepNet. The historical key `SSC-SleepNet` selects the in-house
CNN–Transformer trained with supervised cross-entropy and no contrastive pretraining.
Each model classifies individual epochs. On Sleep-EDF the five-seed
comparison capped the two CNNs at 150 training epochs and the CNN–Transformer at 200.
The ISRUC and DREAMS comparisons, timing runs and noise experiment used a cap of
300. The transfer CNN and its matched F3/O1 comparator used 150.

## Reproduce the paired comparisons and sensitivity analyses

From the repository root, use the five-seed aggregate for the Sleep-EDF deep
comparators in Table 3. The RF rows use the main evaluation.

```bash
python code/recompute_wilcoxon_main_runs.py \
        --sleep-edf results/sleep_edf/sleep_evaluation_subjects_sleepedf_20261122_113149.csv \
        --isruc results/isruc/sleep_evaluation_subjects_isruc_20261201_022312.csv \
        --dreams results/dreams/sleep_evaluation_subjects_dreams_20261120_201036.csv \
        --fair-sleepedf results/common/_fair5seed_subjects/sleep_evaluation_subjects_fair5seed.csv \
        --out results/common/brb_recheck
python code/check_brb_posthoc.py
```

[Tables S12 and S13](results/common/brb_recheck/posthoc/README.md) distinguish
recording resets from resets at internal gaps, and compare frozen transfer with
out-of-fold prediction on the same F3/O1 inputs. Figure 8 retains the original
six-derivation within-database reference. The checks also recompute the influence
of omitting each participant's test scores on selected mean differences.

---

## Reproduce the manuscript figures

From the repository root, run the following command with NumPy, pandas, SciPy and
Matplotlib installed. The two named targets use the archived results and require
neither raw recordings nor model training.

```bash
python code/build_brb_figures.py workflow hypnogram
```

Omit the two arguments to regenerate all nine figures. The PDFs are written to
`paper/BrainResearchBulletin/figures/`. For compatibility the numeric command-line
keys and filenames retain their original numbering. Use the following mapping
when matching the output to the manuscript.

| Figure | Command-line key | PDF |
| --- | --- | --- |
| 1 | `workflow` or `fig1` | `fig1_workflow.pdf` |
| 2 | `fig2` | `fig2_stage_f1.pdf` |
| 3 | `fig3` | `fig3_confusion.pdf` |
| 4 | `hypnogram` or `fig9` | `fig9_hypnogram.pdf` |
| 5 | `fig4` | `fig4_bands.pdf` |
| 6 | `fig5` | `fig5_channels.pdf` |
| 7 | `fig7` | `fig7_noise.pdf` |
| 8 | `fig6` | `fig6_transfer.pdf` |
| 9 | `fig8` | `fig8_efficiency.pdf` |

Figure 5g–i use a 0–100% scale so that all 1,104 participant-by-band scores are in range.

Figure 1 is a schematic. Its input counts refer to the main comparison.
The band analysis uses two derivations in each database. The study tests
noise added to held-out Sleep-EDF epochs separately from frozen-model transfer
to ISRUC-Sleep.

Figure 4 uses the recording closest to the median SCA-FBTS macro-F1 among
135 scored Sleep-EDF recordings (seed 42). The code checks both models' fold
assignments and reference labels against the archived data. It preserves the
one-minute gap in the scoring timeline. The 10-minute detail is centred on
the first reference N1 epoch in the first contiguous W–N1–N2 sequence.
The shaded N1 intervals come from the reference alone. Symbols on the
SCA-FBTS trace show its missed and false N1 predictions at epoch midpoints.

The figure uses [the scoring timeline](results/jsr/SC4652E0_timeline.json)
and the [recording metrics and predictions](results/phase2/fair_baseline/sleep_edf/20261123_093953/)
for `SCA-FBTS-full` and `TinySleepNet`. The latter is the internal run identifier
for the TinySleepNet-inspired CNN. The example illustrates the timing of errors
in one recording. It does not estimate cohort performance.

## Archived results

The repository includes out-of-fold predictions under
`results/common/oof_confusion_matrices/`, `results/common/band_analysis_oof/` and
`results/common/channel_analysis_oof/`, per-subject metrics under
`results/common/brb_recheck/attribution_per_subject/`, and the recheck tables under
`results/common/brb_recheck/revision2/`.
The [participant scores](results/common/brb_recheck/attribution_per_subject/isruc_channel6ch_per_subject.csv)
also support the paired comparisons of the six five-derivation configurations
with the full ISRUC-Sleep montage in Supplementary Table S11.

The aggregate noise results, selected deep-model predictions and
[ablation inputs](results/phase2/ablation_matrix/sleep_edf/20261123_093953/)
are included. Trained weights, individual noise realisations and the
complete set of epoch predictions across all five deep-learning seeds are
not archived. The training and evaluation scripts are provided.

---

### Earlier analysis snapshots

The third-round checks used `85821a1`. Snapshot `a216865` added the figure
inputs and unified confusion matrices. Snapshot `d40bed3` added the paired
ablation contrasts, N1-protection inputs and corrected error bars for Figure 9.
Snapshot `8d14fd5` clarified the model size units (MiB). The subsequent
changes to Figures 1 and 4 use those same experimental results.

## Software citation

To cite the software, include the commit identifier of the version used.

```bibtex
@misc{scafbts2026,
  title        = {{SCA-FBTS}: Spatial Covariance-based Adaptive Filter-Bank Tangent Space
                  Classification for Sleep Staging from Low-Channel {EEG}},
  author       = {Tan, Huang and Wang, Xinrong and Zhang, Li and Li, Xiangzhu and Yin, Guangqiang},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/fatbaby614/SCA-FBTS}
}
```

This entry will be updated with the journal reference once the paper is accepted.

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

This work uses the Sleep-EDF Expanded database (PhysioNet), the ISRUC-Sleep database and the
DREAMS database. We thank the authors and maintainers of these resources for making their data
publicly available. The implementation builds on the open-source scientific Python ecosystem,
notably NumPy, SciPy, scikit-learn, MNE and PyRiemann.

## Contact

For questions about the code or the experiments, please open an issue at
<https://github.com/fatbaby614/SCA-FBTS/issues>.