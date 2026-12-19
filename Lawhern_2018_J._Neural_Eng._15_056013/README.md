# EEGNet paper-aligned SMR experiment

This folder contains a paper-aligned SMR experiment based on Lawhern et al.
(2018). The 2D UAV controller is intentionally out of scope; future control
experiments should use the classifier's output without mixing UAV results into
the EEGNet reproduction.

1. Load and inspect EEG recordings and event labels.
2. Filter the continuous EEG and extract fixed-length trials.
3. Learn temporal and spatial features with EEGNet.
4. Classify motor-imagery trials and report standard metrics.
5. Keep the classifier output separate from any later feedback or 2D UAV
   controller.

The 2D UAV dynamics and control are deliberately outside this implementation.
The existing dataset is read from the repository's `data` directory; scripts
and generated results stay inside this paper folder.

## Paper-aligned SMR workflow

The available data are BCI Competition IV-2a, stored as MOABB MATLAB session
files (`A01T.mat` through `A09E.mat`): 250 Hz, 22 EEG channels, four classes,
and 288 labeled trials per session. `src/paper_smr.py` implements the paper's
SMR preprocessing: resample to 128 Hz, apply a causal third-order Butterworth
4–40 Hz filter, standardize
continuously with exponential moving mean/variance (decay 0.999), and epoch
from 0.5 to 2.5 seconds after the cue. In the local MAT files the cue is two
seconds after the trial marker, so the marker-relative interval is 2.5 to
4.5 seconds. Artifact flags are retained for reporting; they do not remove
trials or change labels.

`run_paper_smr.py` evaluates EEGNet-4,2, EEGNet-8,2, DeepConvNet,
ShallowConvNet, and FBCSP. The CNNs use Adam, categorical cross-entropy, up to
500 epochs, and weights selected by minimum validation loss. EEGNet uses the
paper's 32-sample SMR temporal kernel and dropout 0.5 within-subject / 0.25
cross-subject. The within-subject protocol uses four folds: two blocks train,
one validates, and one tests.
Because the paper does not specify how its four blocks map to the six BCI
Competition runs, this implementation transparently uses four consecutive
equal-size blocks of 72 trials in recorded order. This block interpretation,
batch size 16, EMA epsilon 1e-4, and the random seed are implementation
choices, not claims of exact reproduction details. Accuracy is the primary
comparison metric; kappa and macro-F1 are supplementary.

The cross-subject protocol, for each target subject, trains on five randomly
selected other subjects' session-T recordings, validates on the remaining
three subjects' session-T recordings, and tests on the target's official
session-E data. Ten random selections per target produce 90 folds. This
analysis requires all nine subjects even when `--subjects` limits the target
subjects being evaluated.

The FBCSP baseline uses nine 4-Hz filter banks, four CSP components per
one-vs-rest class and bank, Ledoit-Wolf covariance shrinkage, and elastic-net
logistic regression. Its regularization grid is selected on the validation
set because the paper does not provide the exact grid. The filter-bank
implementation currently filters the extracted standardized epochs, so
filter-edge behavior is not guaranteed to match a continuous-recording FBCSP
pipeline exactly.

The EEGNet implementation uses temporal convolution, depthwise spatial
convolution, separable convolution, batch normalization, ELU, average pooling,
dropout, max-norm constraints, and softmax classification. Preprocessed epochs are cached below `results/paper_smr/`; each timestamped
run saves its protocol, fold scores, test predictions, best weights, and log.
Completed folds are written immediately and can be resumed. The previous
zero-phase-FIR partial run is marked invalid for paper comparison and must not
be resumed.

The EEGNet and reference CNNs receive the continuously standardized samples
directly; no additional microvolt scaling is applied after standardization.

## Legacy project adaptation

`run_experiment.py` remains the earlier project-specific T-to-E experiment. It
uses a different filter, epoch interval, and validation protocol; its outputs
are not paper-reproduction results and must not be compared as if they were.

## Environment

Use Python 3.13 (the interpreter available in the current workspace) and
install the dependencies from this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The TensorFlow dependency is required to build and train EEGNet. This project
uses the local `.venv` so its dependencies remain separate from the workspace
environment.

## Run the paper-aligned experiment

From this folder, with the data in the repository's existing `data` directory:

```powershell
.\.venv\Scripts\python.exe .\run_paper_smr.py --analysis all --models all
```

Run a smaller subject subset first:

```powershell
.\.venv\Scripts\python.exe .\run_paper_smr.py --analysis within --subjects 1 --models EEGNet-4,2
```

Interrupt with Ctrl+C to preserve completed folds, then resume with:

```powershell
.\.venv\Scripts\python.exe .\run_paper_smr.py --resume .\results\paper_smr\paper_YYYYMMDD_HHMMSS --analysis all --models all
```

Set `BCI2A_DATA_DIR` to the folder containing `A01T.mat` through `A09E.mat` if
the data are stored elsewhere. New scripts, caches, logs, model weights, and
results stay inside this paper folder.
