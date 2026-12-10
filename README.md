# Two tracking models — code and usage

Scope: original landing-position experiments only. No white-dot survey data or orientation model. This is implementation documentation, not a report draft.

## Run the tested Python implementation

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest test_models.py
python run.py
```

The anonymized trial and video-center tables are already included. To rebuild them from the original archive:

```sh
python prepare.py '/path/to/Physical Context.zip'
```

`--passed-only` optionally filters comprehension checks; this is not the full original participant exclusion pipeline. Default: one valid click with normalized coordinates per trial. One session lacks usable coordinates. Re-run after changing the data. The included data contains 5,470 trials, 118 participants, 24 non-mirrored clips and 484 fully visible video frames. Mirrored trials use the original analysis's normalized horizontal coordinates. Raw IDs are not included. The ground truth is used only for error evaluation.

## Run the corresponding Gen.jl implementation

Julia was not installed in the execution environment, so these files require local testing. The Python implementation was executed and unit-tested.

```sh
julia --project=. -e 'using Pkg; Pkg.add(["Gen", "CSV", "DataFrames", "Optim"])'
julia --project=. run.jl
```

`src/models.jl` includes Gen generative functions `physical_trial` and `kalman_trial`. Maximum likelihood uses the exact Gaussian marginal rather than sampling latent variables during optimization. The Julia runner reports fold-level held-out predictions and condition-level metrics; the Python runner additionally generates plots and predictive variability summaries.

## Files

- `prepare.py`: read the original trial CSVs, extract purple ball centers from actual visible video frames, and create grouped participant splits.
- `src/models.py`, `src/models.jl`: physical and Kalman trackers.
- `run.py`, `run.jl`: fit noise parameters, evaluate on held-out participants, and export results.
- `test_models.py`: tests for the physical equations, Kalman state estimates, covariance, and horizontal readout.
- `data/trials.csv`, `data/observations.csv`: anonymized responses and visible-frame positions.
- `results/visible_pooled/`: executed Python fit, parameters, held-out predictions, log-likelihood and variability graphs.

## Configurable assumptions (review with teammate/TA)

The physical simulator uses the original stimulus geometry (shelf edges 200 or 290 px, shelf top 250 px, radius 20 px, ground top 20 px, gravity 350 px/s²), estimated velocity from the last eight visible video frames, ideal support until the center reaches the edge, then free flight. The closed-form solution is used instead of a time-stepping engine. It omits friction, air drag, edge tipping and rotation. Starting velocity and final response have additive Gaussian uncertainty. Fitting the two noise terms may be weakly identified because fall heights are nearly constant.

By default only the visible shelf provides support; the line condition starts unsupported at the end of observation. This is an implementation assumption, not a confirmed account of human cognition. If the TA wants an inferred invisible shelf in the line condition, run `python run.py --support both` or `julia --project=. run.jl --both`. Both alternatives leave original video measurements unchanged. Original instructions/practice differences are labeled by experiment; the models do not parse words.

The Kalman tracker has state [x,y,vx,vy], a constant-velocity transition, independent Gaussian white-acceleration process noise on each axis, and position observation noise. A strictly horizontal tracker cannot deterministically predict a ground intersection. The implemented horizontal readout uses a fitted prediction horizon after the last observed frame. This is a provisional readout, not a simulated landing event. Since x and y are independent and responses are horizontal coordinates, vertical process noise is NOT identifiable by this likelihood and is held fixed (100 px²/s³). Observation SD is fixed at 2 px. Python options `--qy` and `--observation-sd` allow changes; Julia constants are at the top of `run.jl`. Horizontal process noise, response SD, and horizon are fitted. The physical and Kalman models are compared with pooled parameters by default; `--by-condition` fits separate parameters per experiment/condition in both runners. No model-selection mixture is included.

The original data includes a floor-contact outcome, not direct perceptual velocity measurements. The reported likelihood assumes independent continuous Gaussian responses, including occasional out-of-screen probability mass. It does not model participant-specific bias, response truncation, or lapses. Boundary-hitting noise estimates and held-out fit metrics require review. Results are computational outputs for inspection; research interpretation and report writing are left to the students.
