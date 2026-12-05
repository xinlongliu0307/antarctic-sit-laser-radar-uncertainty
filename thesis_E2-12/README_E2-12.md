# Thesis Chapter 4, examiner comment E2-12: Figure 4.5 vs Figure 4.7

This folder is a record of a correction made to Chapter 4 of the PhD thesis (Liu, University of Tasmania), in response to examiner comment E2-12. It is not part of the manuscript analysis on the `main` branch.

## The issue

At sigma_delta = 0.20, the examined Figure 4.7 (penetration-uncertainty sweep, `R3_Fig03b_sweep_delta.pdf`) showed about 55% penetration and 25% sea-ice density. Figure 4.5 (variance decomposition, `R3_Fig02_ExpB_truncnorm.pdf`) showed about 40% and 42%.

## Cause

The examined sweep (`results/examined_R3_delta_sweep_v1.csv`) was computed on 14 April 2026. That run differed from Figure 4.5 in two ways:

- It used an earlier sea-ice density prior, applied uniformly to all regions.
- It ran on all 65,165 matchups.

Figure 4.5 (`R3_Step02_v4_coupled.py`) was made later, with two differences:

- It used the regional priors: western Weddell 882 +/- 23.0 kg m-3, elsewhere 916.7 +/- 35.7 kg m-3, all capped at 940 kg m-3.
- Its one-at-a-time decomposition ran on a fixed 5,000-matchup subsample.

The sweep was not recomputed after the regional priors were adopted.

## Correction

`R3_Step03b_delta_sweep_E212b.py` loops over sigma_delta using the Experiment B routine of `R3_Step02_v4_coupled.py`, with the same subsample (`results/E212_idx_sub.npy`) and the same per-parameter seeds (300 + ip). Only the penetration draw takes sigma_delta from the loop. Experiment A is run first, unchanged, so that `default_rng(42)` reaches the same state before the subsample is drawn.

The script is generated from the thesis-era code (`thesis_code/`, commit 70f8d88, "M3 analysis code at RSE submission") by `E212_make_sweep_v2.py`. `R3_Step05_E212_fig47.py` is the thesis-era figure script with its output folder and sweep input redirected.

## Verification

At sigma_delta = 0.20 the corrected sweep reproduces Figure 4.5 exactly. The reference is `results/R3_ExpB_d070_v4.json`, renormalised to 100%.

| Region | Figure 4.5 rho_i / delta (%) | Sweep rho_i / delta (%) |
|---|---|---|
| Weddell | 40.6 / 42.1 | 40.6 / 42.1 |
| Western Weddell | 39.8 / 48.2 | 39.8 / 48.2 |
| Eastern Weddell | 41.3 / 37.6 | 41.3 / 37.6 |
| Ross | 43.9 / 38.0 | 43.9 / 38.0 |
| All | 42.0 / 40.4 | 42.0 / 40.4 |

The largest difference is 0.000 percentage points (`results/sweep_E212b.log`).

## Result

The crossover is the sigma_delta at which the penetration share overtakes the density share. It is found by linear interpolation between sweep points:

| Region | Crossover |
|---|---|
| Western Weddell | 0.185 |
| Weddell | 0.197 |
| All | 0.204 |
| Eastern Weddell | 0.211 |
| Ross | 0.217 |

The thesis reports this as 0.19--0.22, in place of the examined 0.10--0.15. The corrected figure is `figure/R3_Fig03b_sweep_delta.pdf`.

## Reproducing on NCI Gadi

1. Put the four files of `thesis_code/` in one folder, together with the input `R3_input_d070_verified.pkl`, which the config reads from its `M3_OUTPUT` folder.
2. Run `python E212_make_sweep_v2.py` in that folder. It writes the two `_E212` scripts.
3. Edit the hard-coded `/g/data/gv90/xl1657/phd/thesis_E2-12` paths if needed.
4. Run with `run_E212b.pbs`: about 19 minutes and 6 GB on one normalbw node.
