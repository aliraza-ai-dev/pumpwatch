# PumpWatch | Hydraulic leakage classification

[Interactive dashboard](https://alirazaml.me/demos/pumpwatch/) · [Portfolio case study](https://alirazaml.me/#/projects/pumpwatch)

**A perfect ranking can still miss 107 leaks.** This experiment asks whether a classifier trained on one cooler condition can detect internal pump leakage under another. It uses measured 60-second cycles from a hydraulic test rig. The output describes a completed cycle and cannot predict time to failure or certify equipment safety.

![Threshold and cycle review](preview.png)

## Explore the result

Open [web/index.html](web/index.html) locally after downloading this repository. The browser replays all 741 holdout scores without a server. Reset to 0.35 and inspect cycle 1716. The recorded weak leak scored 0.09349 and was missed. The slider is for diagnosis only. Retuning on the holdout would compromise the evaluation.

## Reproduce

From this folder, use Python 3.12 in a clean virtual environment.

```sh
python -m pip install -r requirements.txt
python train.py
python -m unittest -v
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Visit http://127.0.0.1:8000 for the dashboard or http://127.0.0.1:8000/docs for POST /score. Copy the ten fields from example.json into the request. The API computes a new score from sensor summaries. No label is needed. Restart the server after retraining. Build the model locally and load only trusted artifacts.

Optional container commands are docker build -t pumpwatch . and docker run --rm -p 127.0.0.1:8000:8000 pumpwatch. The recipe trains and tests during build. Container execution has not been verified.

## Method

- collect.py computes mean and population SD for FS1 flow, PS1 pressure, EPS1 power, VS1 vibration and TS1 temperature. Units are L/min, bar, watts, mm/s and °C. Each source matrix uses one row per cycle. Aggregation avoids aligning incompatible sample rates.
- pipeline.py maps pump grades 1 and 2 to leakage. Grade 0 is negative. Cycle ID, leakage grade and cooler setting are excluded from model inputs.
- The split holds out operating conditions on one rig. Train at 3% cooler efficiency (732 cycles), select at 20% (732), test at 100% (741). This is neither a future-time split nor external plant validation.
- train.py compares scaled logistic regression with a 150-tree random forest at five cutoffs. F2 emphasizes recall. Ties prefer fewer false alarms, then a higher cutoff. The training-only model stays frozen to preserve the selected score scale.
- results/validation.csv records all ten comparisons. results/metrics.json and results/holdout.csv contain fixed test metrics and per-cycle outcomes. template.html becomes the self-contained web report. The API expects ordered features via pipeline.FEATURES.

## Results

The no-alert validation baseline missed all 328 positives. Logistic regression also emitted no alerts at the tested cutoffs. The forest scored F2 = 1 at 0.20 and 0.35 on validation. The tie rule chose 0.35.

| Holdout grade | Flagged | Unflagged |
|---|---:|---:|
| No leakage | 0 | 413 |
| Weak | 57 | 107 |
| Severe | 164 | 0 |

Precision was 100% on this sample, recall 67.38% and F2 0.721. Weak-leak recall was only 34.76%. ROC AUC and average precision were both 1.0 because every positive outranked every negative, even though many positives fell below the validation cutoff.

The operating regimes differ and adjacent cycles may be correlated. The scores are uncalibrated. The experiment uses a small set of sensors on one controlled rig. Before any broader claim, collect independent rigs, reserve separate calibration data and evaluate false alarms and misses by operating regime. No field performance, cost savings or advance warning is implied.

## Data credit and refresh

N. Helwig, E. Pignanelli and A. Schütze (2015), [Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21), UCI Machine Learning Repository. Data licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included data and replay adapt the original measurements by selecting five channels, summarizing each cycle to six decimals, retaining two condition codes and adding predictions. Attribution is not endorsement.

The derived CSV is included. To reproduce it, download the [original UCI archive](https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip) and run python collect.py path/to/archive.zip. This rewrites data/cycles.csv. Then rerun training and tests.
