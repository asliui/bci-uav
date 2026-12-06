# Motor imagery BCI for a simulated UAV

Experimental code for an undergraduate thesis: a motor-imagery brain-computer
interface trained on BCI Competition IV dataset 2a (MOABB name `BNCI2014_001`).
Session T is the only session used for training and model selection. Session E
is held out for evaluation.

Steps 3.1-3.3 are implemented. Later steps are not in this tree yet.

## Environment (step 3.1)

Python 3.11.9, virtual environment in `.venv`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Pinned direct packages: MNE 1.13.2, MOABB 1.7.2, scikit-learn 1.9.1, NumPy 2.4.6,
SciPy 1.17.1, pandas 3.1.2, Matplotlib 3.11.2, pyriemann 0.12.

On this machine the IPv6 route to public download hosts was extremely slow.
`src/config.py` forces IPv4 name resolution before MOABB downloads. That change
is process-local and does not edit the system network configuration.

## Download and inspection (steps 3.2-3.3)

From the project root:

```powershell
.\.venv\Scripts\python.exe notebooks\03_dataset_inspection.py
```

The script downloads subjects 1-9, sessions T and E, into `data/mne_data/`.
MOABB 1.7 stores this dataset as MATLAB files (`A01T.mat` ... `A09E.mat`), one
file per session, not as the original GDF files. Re-running the script reuses
those files.

`results/subject1_summary.csv` has one row per run in subject 1's two files.

The random seed is 42 (`src/config.py`). It is not used for this inspection
step. Later splits and models must import it from there.

## What the files actually contain

MOABB's `dataset.event_id` is:

```text
{'left_hand': 1, 'right_hand': 2, 'feet': 3, 'tongue': 4}
```

Each session file has 9 runs and 25 channels, sampled at 250 Hz. Runs 1-3 have
the class-name field but no trial labels (EOG/baseline blocks). Runs 4-9 are
the motor-imagery runs: 48 trials each, 12 per class. MOABB drops the three
empty runs and returns 6 runs under the session keys `0train` (T) and `1test`
(E).

The 25 channels in the file are 22 EEG and 3 EOG. After loading, MNE channel
types are `eeg` for the EEG names below, `eog` for `EOG1`, `EOG2`, and `EOG3`,
plus a `STI` stim channel that MOABB adds:

```text
Fz, FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6,
CP3, CP1, CPz, CP2, CP4, P1, Pz, P2, POz
```

The MATLAB file does not store the original GDF integers. It stores class
names and a numeric label `y`, plus an artifact flag. Those fields correspond
to the competition codes as follows:

| Stored in the MAT file | MOABB event / annotation | GDF code | Meaning |
| --- | --- | --- | --- |
| `left hand`, `y = 1` | `left_hand` = 1 | 769 | left hand |
| `right hand`, `y = 2` | `right_hand` = 2 | 770 | right hand |
| `feet`, `y = 3` | `feet` = 3 | 771 | feet |
| `tongue`, `y = 4` | `tongue` = 4 | 772 | tongue |
| `artifacts = 1` | annotation `bnci_artifact` | 1023 | rejected trial |

Subject 1, session T, trials marked rejected in runs 4-9: 2, 4, 3, 1, 2, 3
(15 of 288). Session E: 3, 2, 1, 1, 0, 0 (7 of 288). Each imagery run still
contains all 48 class labels; the artifact flag does not replace the class.

## Layout

```text
data/        downloaded BNCI files
notebooks/   runnable step scripts
src/         reusable modules
figures/     plots (from step 3.4 onward)
results/     tables
```
