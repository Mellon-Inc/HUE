# Benchmarks

This page has the full comparison behind the table in the [README](../README.md), with the measurement conditions. Reference numbers are those of the README.

We report the State Matching Score (SMS), the state detection metric of TSB-SEG [1]. Higher is better, and 1 is a perfect segmentation.

## Held-out data

We set aside two public data sets before the method was finished, froze HUE, and ran it on them once. The first is *Pneumatic Pressure and Electrical Current Time Series in Manufacturing* [2], recorded at 100 Hz on a station that tests small electric drives at the end of their assembly. The labels are the steps of the station's controller. The data set has no short name, and we call it *electric drive test*. The second is PAMAP2 [3], recorded with body-worn sensors and averaged from 100 Hz to 10 Hz. We ran every method in Table 1 ourselves, on the same series, with the default settings of TSB-SEG. The baselines other than CLaP were run after the HUE results were known; HUE was not changed.

**Table 1.** Mean SMS and median run time per series, all measured by us. Best score in bold.

| Method | Electric drive test [2] (76 series) | Time | PAMAP2 [3], 10 Hz (9 series) | Time |
|:--|--:|--:|--:|--:|
| Time2State [8] | **0.906** | 26 s | 0.497 | 29 s |
| E2USD [7] | 0.881 | 8.4 s | 0.559 | 8.3 s |
| HUE | 0.838 | 0.6 s | **0.698** | 2.1 s |
| HDP-HSMM [9] | 0.763 | 13 s | 0.312 | 14 s |
| CubeMarker [5] | 0.487 | 3.0 s | 0.253 | 1.4 s |
| CLaP [6] | 0.447 | 75 s | 0.568 | 849 s |
| AutoPlait [4] | 0.419 (74 finished) | 5.1 s | 0.381 | 58 s |

Time2State and E2USD score higher than HUE on the electric drive test. Time2State is better on 69 of the 76 series, and its mean is higher by 0.069 (95% bootstrap interval 0.046 to 0.093). On PAMAP2, HUE has the highest mean and is better than Time2State and E2USD on all nine series. HUE is the fastest method on the electric drive test and the second fastest, after CubeMarker, on PAMAP2.

The 76 series of the electric drive test come from one machine and resemble each other, so the interval is probably too narrow. We excluded a 77th series because CLaP stopped on it with an error unrelated to the method. AutoPlait stopped with an error on two series; its mean is over the other 74. Time2State and E2USD train a neural encoder on each series, and we ran them with one random seed. We ran all methods on a CPU, four series at a time on a four-core machine.

Most of the difference to Time2State comes from slow drift. In 19 of the 76 series, HUE splits a long step into several states because the line pressure drifts during it, and in one series HUE merges the two long steps. These 20 series account for 82% of the difference. In the other 56 series, the means are 0.899 for HUE, 0.916 for Time2State and 0.885 for E2USD. Time2State and E2USD normalise all channels with one mean and one variance. The pressure varies less than the current in its raw units, so they hardly see the drift. When we normalised each channel separately, as HUE does, their means on the 20 series fell from 0.879 to 0.719 (Time2State) and from 0.867 to 0.751 (E2USD). HUE scores 0.666 on these series.

The score on the electric drive test does not mean that HUE found every step. A series has a median of 23 states and HUE returns 3. The three longest states cover 94% of the time in the median series, so a segmentation without the short steps can still score high. Labelling the whole series as one state scores 0.403 on this data and 0.287 on PAMAP2.

## TSB-SEG

Table 2 covers five of the eight data sets of TSB-SEG. **HUE was developed on half of these series, so Table 2 is not a held-out comparison.** An earlier version had been scored on the other half. The scores of HUE and CubeMarker are ours. All other scores are the published results of the benchmark [1] and were not rerun.

The methods are grouped by the information they receive. Methods in the first group use one fixed setting. In the second group, the setting with the best score was selected for each data set using the ground truth. Methods in the third group were selected in the same way and were also given the true number of states.

**Table 2.** Mean SMS per data set. Number of series in parentheses. Best score per column in bold.

| Method | ActRecTut (2) | MoCap (9) | PUMP (120) | SKAB (34) | TSSB (75) |
|:--|--:|--:|--:|--:|--:|
| *One fixed setting* | | | | | |
| HUE (ours) | 0.747 | **0.890** | 0.551 | 0.732 | 0.816 |
| CubeMarker [5] (ours) | 0.358 | 0.797 | -0.113 | 0.716 | 0.437 |
| AutoPlait [4] | 0.307 | 0.864 | 0.145 | 0.726 | 0.394 |
| CLaP [6] | 0.397 | 0.740 | 0.030 | 0.622 | 0.856 |
| E2USD [7] | 0.680 | 0.765 | 0.302 | 0.482 | 0.432 |
| Time2State [8] | 0.690 | 0.837 | 0.294 | 0.437 | 0.457 |
| GGS [10] | 0.419 | 0.589 | 0.239 | 0.288 | 0.447 |
| *Tuned with the ground truth* | | | | | |
| CLaP [6] | 0.591 | 0.783 | 0.039 | 0.622 | 0.864 |
| E2USD [7] | 0.777 | 0.765 | 0.374 | 0.482 | 0.432 |
| Time2State [8] | 0.775 | 0.837 | 0.411 | 0.493 | 0.468 |
| GGS [10] | 0.510 | 0.617 | 0.464 | 0.464 | 0.497 |
| HDP-HSMM [9] | 0.626 | 0.691 | -0.045 | 0.697 | 0.587 |
| *Tuned, and given the number of states* | | | | | |
| CLaP [6] | 0.566 | 0.826 | 0.257 | 0.737 | **0.903** |
| E2USD [7] | 0.838 | 0.748 | 0.404 | 0.752 | 0.614 |
| Time2State [8] | 0.802 | 0.847 | 0.469 | **0.865** | 0.677 |
| GGS [10] | 0.284 | 0.648 | **0.560** | 0.714 | 0.508 |
| HDP-HSMM [9] | 0.543 | 0.675 | -0.041 | 0.809 | 0.569 |
| TICC [11] | **0.865** | 0.802 | 0.542 (40 of 120) | 0.848 | 0.553 |
| Hidalgo [12] | 0.322 | 0.316 | - | 0.589 | - |

HUE does not lead on every data set. With one fixed setting, CLaP is better on TSSB (0.856 against 0.816). Tuned with the ground truth, E2USD and Time2State are better on ActRecTut. Several methods that are told the number of states score above HUE on SKAB, and CLaP reaches 0.903 on TSSB.

We leave out the other three data sets of TSB-SEG. HAS is licensed for non-commercial use only, and USC-HAD and UTSA have no explicit licence.
