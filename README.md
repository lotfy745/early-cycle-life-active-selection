# Early prediction of lithium-ion battery cycle life across batches using active source-cell selection

Code, processed data and results for the manuscript

> M. L. Abouyoussef, N. I. Atallah, A. M. Elshaer, A. E. Abd-elnaby.
> *Early Prediction of Lithium-Ion Battery Cycle Life Across Batches Using Active Source-Cell Selection.*

The study uses the 124 LFP/graphite cells of the Stanford–MIT dataset. Each of the three batches is held out in turn
(leave-one-batch-out), and the source cells used for training are chosen by random, uncertainty, diversity and hybrid
selection at seven labeling budgets, with 20 repeats. Three models are compared: Extra Trees and an MLP on 148
engineered descriptors, a 1D-CNN on nine aligned 1000-point curves, and the one-feature linear model of Severson et al.

## Contents

| Folder | What it holds |
|---|---|
| `src/` | All scripts used for the results in the paper |
| `data/features/` | Early-cycle descriptors of every cell (first 100 usable records), the input of the descriptor pipeline |
| `data/processed/` | Descriptor table used by all models (`stanford_active_learning_features.csv`), the 1D-CNN input curves in both versions (`*_curves.npz` and `*_curves_aligned.npz`) with their manifests, cell metadata and the list of rejected records |
| `results/Li_Bt_2/` | Extra Trees and MLP: metrics, predictions, selected cells, statistics, logs and figures. Also the 1D-CNN with the first input version (Section S4.5 of the Supplementary Information) |
| `results/Li_Bt_2_aligned/` | 1D-CNN with the aligned input, as reported in the main text, and its comparison with Extra Trees |
| `results/Li_Bt_2_linear/` | One-feature linear model: selection experiment and two-sided paired tests for all three models |
| `results/*.txt` | Output of the two full-source checks of the linear model |

Every run stores its seed, fold, budget, selected cells, predictions and metrics, so each number in the paper can be
traced to a file here.

## Source data

The raw data are **not** redistributed here. They are the three MATLAB batch files of

K. A. Severson et al., *Data-driven prediction of battery cycle life before capacity degradation*, Nature Energy 4 (2019) 383–391,
[doi:10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8), available at <https://data.matr.io/1/>.

The files in `data/` are derived from them. Please cite Severson et al. when you use them.
The check of the linear model in Table S13 uses the curves of <https://github.com/petermattia/revisit-severson-et-al>.

## Requirements

The versions used for the paper (Table 2 of the manuscript) are in `requirements.txt`. The 1D-CNN was trained on an
NVIDIA GPU with CUDA 13.0; the other models run on a CPU.

```bash
pip install -r requirements.txt
```

## Reproducing the results

Run every command from the repository root.

1. **Descriptors.** `python src/audit_early100_features.py` repeats the outlier check (Tables S1 and S2).
   `python src/build_active_learning_feature_table.py` rebuilds the descriptor table; it writes to
   `data/processed/Li_Bt_2/`, whereas the models read the copy in `data/processed/`.
2. **Extra Trees.** `python src/run_active_learning_baseline.py`, then `python src/analyze_active_learning_results.py`.
3. **MLP.** `python src/run_mlp_baseline.py`, then `python src/compare_feature_models.py`.
4. **1D-CNN, aligned input (main text).** `python src/rerun_cnn_aligned.py all` writes `results/Li_Bt_2_aligned/`.
   The steps `check`, `build`, `full`, `active` and `analyze` can also be run one at a time.
   `src/run_aligned.sh` is the wrapper we used on our workstation and assumes its Python environment.
5. **1D-CNN, first input (Section S4.5).** `run_1dcnn_baseline.py`, `run_deep_active_cell_selection.py`,
   `analyze_deep_active_learning_results.py` and `compare_feature_and_deep_active_learning.py` write to `results/Li_Bt_2/`.
6. **Linear model.** `python src/run_linear_selection.py` (a few seconds; NumPy, pandas and SciPy only) writes
   `results/Li_Bt_2_linear/` and the two-sided tests of all three models. `python src/lobo_baseline_own_features.py`
   gives the full-source errors, and `python src/lobo_one_feature_baseline.py <path-to-revisit-severson-et-al>` the check in Table S13.
7. **Figures.** `python src/plot_paper_figures.py` draws Figures 3–6 and the supplementary learning curves and heat maps into `results/paper_figures/`.

## Not included

- The raw MATLAB files and the per-cell dictionaries made from them (`data/raw/`, `data/interim/`, about 8 GB each).
  `build_stanford_manifest.py` and `build_1dcnn_dataset.py` need `data/interim/`, and `build_stanford_manifest.py`
  contains an absolute path that has to be edited.
- The scripts that read the MATLAB files and computed `data/features/stanford_mit_early100_features.csv`.
  The pipeline in this repository starts from that table and from the curves in `data/processed/`.
- Trained network weights (`.pt` files). They are available from the corresponding author.

## License

The code is released under the MIT License (see `LICENSE`). The data in `data/` are derived from the dataset of
Severson et al., and the terms of that dataset apply to them.

## Contact

Mohammed L. Abouyoussef, Kafrelsheikh University — lotfy745@gmail.com
