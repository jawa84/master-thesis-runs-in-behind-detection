# Automated Detection of Runs in Behind from Positional Tracking Data
 
This repository contains the code of the master's thesis "**TODO: thesis title**" (**TODO: author, year**).
 
## Overview
 
Standard match data in football record on-ball actions, such as passes and shots, but not the runs that players make
without the ball. One important off-ball movement is the run in behind: an attacking player moves past a defender
toward the opponent's goal line. Analysts have to find these runs by watching full matches, which limits studies to
small samples. Automating this is difficult because the runs are rare and resemble other movements, and whether a
movement is a run in behind depends on the other players, the ball and how the situation develops.
 
We develop a pipeline that combines rules with learning, with two goals: to reduce the material for manual review,
and to detect runs in behind automatically. Rules derived from an expert definition first narrow a match down to a
few candidates (pre-filter). An annotator can review these, or a classifier trained on annotated examples decides
which of them are runs in behind. For this classifier, we compare feature-based models (XGBoost, TabPFN, TabICL),
graph neural networks and ensembles. On four annotated professional matches, the pre-filter discards 99 % of all
movement segments and keeps 306 of the 310 annotated runs. This leaves about 440 short events per 90 minutes for
manual review. With each match held out from training in turn, a stricter rule set alone reaches an F1 score of about
0.46, and the pipeline with an ensemble of TabPFN and a graph neural network reaches about 0.65.
 
## Repository structure
 
| Folder | Content |
|---|---|
| `src_utils` | download of the data, segments, labels, reuse of the trained models |
| `src_discretization` | discretization that cuts the movements into segments |
| `src_features` | features of the segments and their checks |
| `src_rule_based` | pre-filter, standalone rule set, rule analyses, baseline of Forcher et al. |
| `src_tabular` | tabular models, evaluation, reports, follow-up analyses |
| `src_GNN` | graph construction, pretraining and training of the graph neural networks (GNNs) |
| `src_pipeline` | pipeline for a new match |
| `resources` | annotations, playing directions, trained models, reference results |
| `requirements` | package versions of the six environments |
 
## Usage
 
**Only want to detect runs in behind in a new match?** Follow the short guide in [PIPELINE.md](PIPELINE.md).
 
The trained models are provided, so you can reuse them or train the models yourself:
 
```
                 0. Install dependencies
                 1. Get the data
                 2. Segments, labels, features
                 3. Apply the rules
                            |
            +---------------+---------------+
            |                               |
   REUSE SAVED MODELS              TRAIN MODELS YOURSELF
            |                               |
 4. Copy the trained models         (skip step 4)
            |                               |
 5. Only the coverIoU graphs        5. All graphs, pretraining
    (only needed for step 7)                |
            |                               |
 6. Only the report:                6. run_all_models.sh
    compare_models.py report                |
            |                               |
            +---------------+---------------+
                            |
                 7. Follow-up analyses (optional)
                 8. New match (with saved models: needs only 0,
                    the match files from step 1, and 4)
```
 
Do not run `run_all_models.sh` after step 4, unless you want to replace the provided predictions.
 
Start each code block in the main folder of the repository, and return to it after a block that contains `cd`. The
comments in the code blocks name the conda environment of each Python command (see step 0). The `.sh` scripts choose
their environments themselves.
 
Some names in the code differ from the terms in this README:
 
| Name in the code | Meaning |
|---|---|
| `lowestfn` | pre-filter |
| `highestprec` | standalone rule set (the stricter rules) |
| `gnn_all_pre_tuned` | pretrained and tuned GNN, part of the final ensemble |
| `overlap`, `argmaxIoU`, `coverIoU` | three strategies for labeling the segments (see step 2) |
 
### 0. Install dependencies
 
The experiments ran with Python 3.12 in six conda environments. The exact versions are in `requirements/<env>.txt`:
 
| Environment | Steps |
|---|---|
| `discretization` | discretization, features, graph construction, Forcher et al. baseline, trajectory plots |
| `xgboost` | labels, rules, XGBoost, evaluation and reports, follow-up analyses |
| `tabpfn` | TabPFN (checkpoint `tabpfn-v3.5-20260909`) |
| `tabicl` | TabICL (checkpoint `tabicl-classifier-v2-20260212`) |
| `gnn` | GNN pretraining and training |
| `tabNet` | deep tabular baselines (MLP, FT-Transformer) |
 
```
conda create -n xgboost python=3.12
conda activate xgboost
pip install -r requirements/xgboost.txt
```
 
The pinned versions of the environments conflict (pandas 2 and 3, three torch builds), so they are kept separate;
`requirements.txt` lists which environment runs which steps, and each `requirements/<env>.txt` lists its scripts.
Install the torch build that matches your CUDA version first; TabPFN, TabICL, XGBoost and the GNN use the GPU. The
run scripts expect the environments in `~/miniforge3/envs`; set `RIB_CONDA_ENVS` to use another folder.
 
The checkpoints of TabPFN and TabICL are not part of the repository. The run scripts work offline
(`HF_HUB_OFFLINE=1`), so each package has to download its checkpoint once before: fit the classifier on any small
table in its environment, without that variable. TabPFN asks you to accept its license on the first use.
 
### 1. Get the data
 
The experiments use the public IDSSE dataset: positions, events and match information of seven professional
matches (Bassek, Rein, Weber & Memmert, 2025, *Scientific Data*, <https://doi.org/10.1038/s41597-025-04505-y>).
The script below downloads it with floodlight and puts the files into `data/datasets/data_idsse/`; nothing has to be
downloaded or moved by hand:
 
```
python src_utils/download_idsse.py      # discretization
```
 
The repository provides the files that are not part of the dataset, in `resources/`:
 
```
resources/annotations/DFL-MAT-all_consolidated.csv   consolidated annotations of the runs in behind (310 runs)
resources/direction_idsse.json                       playing direction per match, team and half
resources/trained/                                   trained models and predictions (step 4)
resources/reference_results/                         result tables of the thesis, for comparison
```
 
The runs in behind were annotated with the annotation app <https://github.com/maxk92/runinbehind-annotation-app>.
Each row is one run (match, half, team, player, start and end frame). The annotations are published to make the
results of the thesis reproducible. They are not intended for use in other projects yet.
 
Annotated matches: J03WMX, J03WN1, J03WOH and J03WQQ (first half only). Unannotated matches: J03WOY (test match of the
pipeline), J03WPY and J03WR9 (GNN pretraining only). Everything else is written by the scripts to `data/results/`
(`data/` may be a symbolic link).
 
### 2. Create the segments, labels and features
 
```
# Segments of the annotated matches (discretization)
python src_utils/write_segments.py
 
# Labels of the three matchings from the annotations (xgboost)
python src_utils/relabel_gt.py write
 
# Features of all segments, then one feature table per matching (discretization)
python src_features/features/features_all.py
 
# Checks of the possession features and of duplicate features
python src_features/validate_possession.py      # discretization
python src_features/test_duplicates.py          # xgboost
```
 
The segments come from the discretization of the runs-in-behind project
(<https://github.com/maxk92/runs-in-behind>, commit `53b3396`). `src_discretization/discretisation.py` is an
unchanged copy of its
[`segmentation/discretisation.py`](https://github.com/maxk92/runs-in-behind/blob/main/segmentation/discretisation.py).
It is included because both the segments of the annotated matches and the pipeline for a new match (step 8) cut
the movements with it, so that training and new matches are segmented in the same way. The file is excluded from
formatting and linting so that it stays identical to the upstream version.
 
An annotated run can span several segments. Three labeling strategies (called matchings in the code) decide which of
these segments count as a run in behind:
 
- `overlap` (overlap labeling): only the segment whose start and end lie closest to those of the annotation is positive.
  The rest of the run is negative.
- `argmaxIoU` (best-IoU labeling): only the segment with the highest intersection over union (IoU) with the annotation
  is positive. The rest of the run is ignored.
- `coverIoU` (coverage labeling): the segment with the highest IoU and every segment that lies at least half inside the
  annotation are positive. The rest of the run is ignored.
 
All paths and constants are in `src_features/features/config.py`. Every file that depends on the labels exists once
per ground-truth matching (`overlap`, `argmaxIoU`, `coverIoU`), selected with `RIB_GT_MATCHING` (default and final
training labels: `coverIoU`).
 
### 3. Apply the rules
 
```
cd src_rule_based/klemp_et_al
python rules_lowestfn.py        # xgboost, pre-filter: candidates per matching
python rules_highestprec.py     # xgboost, standalone rule set
```
 
`analysis/` holds the threshold searches, the leave-one-match-out evaluations and the other rule analyses of the
thesis. Run `python analysis/highestprec_search.py 0.84` before `analysis/highestprec_alternative_set.py`,
`random_baselines.py` and `sensitivity_grid.py`, which read its result.
 
The baseline of Forcher et al. is in `src_rule_based/forcher_et_al/`: `forcher_rules.py` (`discretization`), then
`forcher_eval.py` (`xgboost`).
 
### 4. Reuse the trained models (optional)
 
```
python src_utils/use_trained_models.py      # any environment
```
 
This copies `resources/trained/` to `data/results/`. The scripts load a model that already exists and train it
otherwise. Steps 1 to 3 are still needed for the reports and analyses, because the features and candidates are not
included. The pipeline (step 8) needs only the match files from step 1.
 
| Provided | Used by |
|---|---|
| Predictions of all models for the three matchings | the reports and analyses, without training |
| Pretrained GNN encoders | `src_GNN/train.py`, pipeline |
| Final GNN (`gnn_all_pre_tuned`, `coverIoU`), all folds and seeds | `src_GNN/importance.py`, `seed_spread_gnn.py` |
| Final ensemble trained on all four matches | pipeline (step 8) |
 
With the provided files, build the `coverIoU` graphs (first command of step 5), skip the rest of step 5 and the training in
step 6, and write the reports directly, for example:
 
```
cd src_tabular
export RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=$(cd .. && pwd)/data/results/xgBoost/final/stage2_coverIoU
python compare_models.py report      # xgboost
```
 
The output can be compared with `resources/reference_results/`. The weights of the other GNN variants and of XGBoost
were not saved in the experiments, so only their predictions are provided. TabPFN and TabICL are not trained; they
read the training candidates as context for every prediction.
 
**To train everything yourself**, skip this step. If the files were already copied, delete them first:
 
```
rm -r data/results/gnn/{pretrained_without_J03WOY,importance_models,seed_models} data/results/pipeline/models
```
 
`run_all_models.sh` replaces the predictions.
 
### 5. Build the graphs and pretrain the GNN encoder
 
```
cd src_GNN
for m in coverIoU argmaxIoU overlap; do RIB_GT_MATCHING=$m python build_graphs.py; done     # discretization
python build_pretrain_graphs.py                                                            # discretization
python pretrain.py                                                                         # gnn
```
 
The graphs contain the labels, so they are built once per matching; `run_all_models.sh` (step 6) needs all three. The
final model, the follow-up analyses and the pipeline use only `coverIoU`.
 
### 6. Train and evaluate the models
 
```
src_tabular/run_all_models.sh
```
 
This trains all tabular models and GNN variants for the three matchings with leave-one-match-out
(`compare_models.py predict <model>`, `src_GNN/train.py <variant>`) and writes the reports
(`compare_models.py report`). The run-level evaluation, which merges the kept segments into events and matches them
one-to-one to the annotations, is in `src_tabular/run_level.py`.
 
### 7. Run the follow-up analyses
 
```
src_tabular/run_followups.sh
```
 
Feature importance, the models without pre-filter, the spread over seeds and matches, and balanced accuracy. The
other analyses of the final model are separate scripts in `src_tabular/`: `deep_tabular.py`
(`run_deep_tabular.sh`), `one_se_rule.py`, `random_baselines.py`, `error_analysis.py`, `sensitivity_grid.py`,
`merge_effect.py`, `error_profile.py` and `false_positive_review.py`.
 
`error_analysis.py` needs the output of `src_rule_based/klemp_et_al/analysis/lowestfn_lost_runs.py`. It writes a sheet
of false proposals for a manual review (`error_analysis/fp_review_sample.csv`). A filled-in copy can be passed as an
argument (`python error_analysis.py <review.csv>`); its reasons then appear next to the overlapping events.
 
### 8. Detect runs in behind in a new match
 
```
src_pipeline/run_pipeline.sh J03WOY
```
 
With the saved models, it needs only step 0, the match files from step 1, and step 4; without them, run steps 1 to 5
first. The pipeline uses no labels of the new match. It discretizes the match, computes the features, applies both
rule sets, scores the candidates with the models of `src_pipeline/pipeline_config.json` (trained on the four annotated
matches on the first run, then cached in `data/results/pipeline/models/`) and writes the proposed runs in behind to
`data/results/pipeline/<match>/`. The match files must be in `data/datasets/data_idsse/` and its playing directions in
`resources/direction_idsse.json`.
 
The trajectories of the proposed runs can be plotted next to those of an annotated match with its held-out proposals:
 
```
cd src_pipeline
RIB_GT_MATCHING=coverIoU python heldout_proposals.py     # xgboost
python plot_trajectories.py J03WOY J03WMX                # discretization
```
 
## Notes
 
- **Tested but not included:** features of the space controlled by the runner and the team (Voronoi cells), a second
  version of the influence features that attributes the movement of opponents to the run, and a discretization with
  the 2 Hz filter of the features instead of 0.5 Hz. None of them gave a clear improvement on the four annotated
  matches, so they are not part of the pipeline or of this repository.
- **Licenses of third-party parts:** see `NOTICE`.
 
Each script's docstring describes its inputs, outputs and options. The code is formatted and linted with ruff
(`ruff format .`, `ruff check .`).
 
