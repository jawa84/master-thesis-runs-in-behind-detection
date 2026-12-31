# Detect runs in behind in a new match
 
This guide uses only the practical pipeline with the saved models: raw match data in, proposed runs in behind out. No
annotations and no training are needed, and no IDSSE download is needed for your own match. For the experiments, see
[README.md](README.md).
 
```
 1. Install 4 environments      (once)
 2. Copy the saved models       (once)
            |
 3. Add the 3 files of the match
 4. Add the playing direction
            |
 5. run_pipeline.sh <match_id>
            |
 6. Read the proposals
```
 
Run all commands from the main folder of the repository.
 
## 1. Install the environments (once)
 
The pipeline needs Linux, conda and an NVIDIA GPU. Four of the six environments are enough. If the default torch build
does not match your CUDA version, install the matching build in `tabpfn` and `gnn` before the requirements.
 
```
for e in discretization xgboost tabpfn gnn; do
  conda create -y -n $e python=3.12
  conda run -n $e pip install -r requirements/$e.txt
done
```
 
The script expects the environments in `~/miniforge3/envs`; for another folder, set `export RIB_CONDA_ENVS=<folder>`.
 
The pipeline runs offline, so download the TabPFN checkpoint once. TabPFN asks you to accept its license
(non-commercial use):
 
```
conda activate tabpfn
python -c "
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
TabPFNClassifier.create_default_for_version(ModelVersion.V3_5).fit([[i, i % 3] for i in range(20)], [0, 1] * 10)
print('checkpoint ready')"
```
 
## 2. Copy the saved models (once)
 
```
python src_utils/use_trained_models.py
```
 
To test the installation, download the IDSSE data (step 1 of the [README](README.md)) and run the pipeline (step 5) with
`J03WOY`. Its playing direction is already in the file.
 
## 3. Add the files of the match
 
The match must be in the XML format of the DFL, as in the public IDSSE dataset. Other formats (e.g. CSV or other
providers) have to be converted first. Put three files into `data/datasets/data_idsse/`:
 
```
DFL_02_01_matchinformation_DFL-COM-<competition>_DFL-MAT-<match_id>.xml
DFL_03_02_events_raw_DFL-COM-<competition>_DFL-MAT-<match_id>.xml
DFL_04_03_positions_raw_observed_DFL-COM-<competition>_DFL-MAT-<match_id>.xml
```
 
The names must follow this pattern, because the scripts find the files by name. `<match_id>` is for example `J03WOY`;
use one file of each kind per match.
 
The following XML examples are shortened: `...` stands for omitted attributes or values, and closing tags are left out.
 
**Match information:** teams and players
 
```xml
<General MatchId="DFL-MAT-J03WOY" HomeTeamId="DFL-CLU-00000P" GuestTeamId="DFL-CLU-00000Q" KickoffTime="..." ... />
<Environment PitchX="105.00" PitchY="68.00" ... />
<Team TeamId="DFL-CLU-00000P" TeamName="Fortuna Düsseldorf" Role="home" ...>
  <Player PersonId="DFL-OBJ-0028FW" ShirtNumber="33" Shortname="F. Kastenmeier" Starting="true" PlayingPosition="TW" ... />
```
 
Goalkeepers must have the position `TW`; the rules remove them by this value.
 
**Positions:** one `FrameSet` per person and half, plus one per half for the ball
 
```xml
<FrameSet GameSection="firstHalf" MatchId="DFL-MAT-J03WOY" TeamId="DFL-CLU-00000Q" PersonId="DFL-OBJ-002FZB">
  <Frame N="10000" T="2022-09-10T18:31:32.360+00:00" X="-49.55" Y="-0.11" ... />
<FrameSet GameSection="firstHalf" ... TeamId="BALL" ...>
  <Frame N="10000" T="..." X="-5.34" Y="-0.02" BallPossession="2" BallStatus="0" ... />
```
 
- 25 frames per second, coordinates in meters with the origin at the center of the pitch
- both halves (`firstHalf` and `secondHalf`); extra time is not supported
- the ball needs `BallPossession` (1 = home team, 2 = away team) and `BallStatus` (1 = in play, 0 = dead)
 
**Events:** the time and type of the ball actions
 
```xml
<Event MatchId="DFL-MAT-J03WOY" EventTime="2022-09-10T20:31:31.610+02:00" ...>
  <KickOff GameSection="firstHalf" TeamLeft="DFL-CLU-00000Q" TeamRight="DFL-CLU-00000P">
    <Play Team="DFL-CLU-00000Q" Player="DFL-OBJ-002FXA" Recipient="DFL-OBJ-0025BB" Evaluation="..." ...>
      <Pass ... />
```
 
- times with a time zone; a `KickOff` for each half
- passes and other ball actions with `Team` and `Player` (possession features)
- set pieces: `KickOff`, `ThrowIn`, `FreeKick`, `GoalKick`, `CornerKick`
 
## 4. Add the playing direction
 
Add the direction in which the **home team** attacks to `resources/direction_idsse.json`. Insert the entry inside the
outer braces and separate it from the other matches with a comma:
 
```json
"<match_id>": {
  "Home": {
    "firstHalf": "right_to_left",
    "secondHalf": "left_to_right"
  }
}
```
 
To find it, look at the first `KickOff` of each half in the event file:
 
| `TeamLeft` is ... | Entry for this half |
|---|---|
| the home team | `left_to_right` |
| the away team | `right_to_left` |
 
Check this entry carefully: a wrong direction gives wrong results without an error message. The checks in step 6 may
show it, but do not rely on them.
 
## 5. Run the pipeline
 
```
src_pipeline/run_pipeline.sh <match_id>
```
 
A match takes about 7 minutes on our workstation (24 CPU threads, NVIDIA RTX A5000). To use another GPU than the first,
set `export PIPELINE_GPU=1`.
 
If you change the input files or the direction, delete `data/results/pipeline/<match_id>/` before the next run.
Otherwise the pipeline reuses the segments and graphs of the first run.
 
## 6. Read the results
 
The results are in `data/results/pipeline/<match_id>/`:
 
| File | Content |
|---|---|
| **`rib_proposals_f1.csv`** | **the proposed runs in behind, balanced between missed runs and false proposals** |
| `rib_proposals_recall80.csv`, `..._recall90.csv`, `..._recall95.csv` | longer lists: fewer missed runs, more false proposals |
| `highestprec_events.csv` | proposals of the rules alone, without a classifier |
| `review_f1.csv` | the proposals with facts for a manual check (distance, speed, defensive line, passes, shots) |
| `plausibility.txt` | checks of the input data and the proposals |
 
One row is one run:
 
| Column | Meaning |
|---|---|
| `half`, `start_time`, `end_time` | half and time (min:s) since the start of that half |
| `team`, `player`, `jID`, `position` | the runner, with shirt number |
| `duration_s` | duration in seconds |
| `score` | position among the candidates of this match, from 0 to 1 (values near 1 = most likely a run in behind); not a probability |
 
Look at `plausibility.txt` first. `feature columns missing` and `drift flags` should both say `none`. Otherwise the input
probably differs from the training data, for example in its units, positions or playing direction.
 
On the four annotated matches, each held out from training in turn, about 58 % of the proposals in
`rib_proposals_f1.csv` were correct, and they covered about 76 % of the annotated runs. Check the proposals before you
use them. The longer lists aim to find about 80, 90 and 95 % of the runs. On the same matches, they found 79, 88 and
93 %.
 
