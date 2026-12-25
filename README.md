# HUE

[![PyPI](https://img.shields.io/pypi/v/tshue)](https://pypi.org/project/tshue/)
[![Python](https://img.shields.io/pypi/pyversions/tshue)](https://pypi.org/project/tshue/)
[![CI](https://github.com/Mellon-Inc/HUE/actions/workflows/ci.yml/badge.svg)](https://github.com/Mellon-Inc/HUE/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/HUE/blob/main/examples/quickstart.ipynb)

[日本語版はこちら](README_ja.md)

**HUE splits a time series into states and finds the states that come back.** You do not set the number of states, a window length or a threshold.

![HUE on eleven and a half minutes of pressure and current from a machine that tests electric drives. The bands of HUE and of the ground truth nearly coincide.](assets/hero.png)

*Five small electric drives tested one after another [2]. HUE received only the two signals and found the two long steps in every test. We merged 21 short steps of the ground truth for the figure. We chose the real-data figures of this page among the series that HUE segments well.*

Use it to

- split the log of a machine into the steps of its cycle, and find the same step in every cycle,
- split a wearable recording into activities, such as walking, cycling and climbing stairs,
- label long recordings before you look at them, without training data.

What sets it apart:

- **Best on five of seven data sets without tuning**, against seven other methods ([results](#results)). On PAMAP2 it scores 0.698, and the next method 0.568.
- **One equation.** The cuts, the number of states and the labels minimise a single code length.
- **Fast on a CPU.** The median series of 9 channels and more than 300,000 samples takes 7 seconds. The method is about 500 lines of Python on numpy and numba.

## Contents

- [Quick start](#quick-start)
- [Method](#method)
- [Results](#results)
- [API](#api)
- [Limitations](#limitations)
- [References](#references)
- [Citation](#citation)
- [License](#license)

## Quick start

```bash
pip install tshue
```

HUE requires Python 3.10 or later. The first call compiles the inner loops, which took about 12 seconds on our machine. Later calls reuse the compiled code.

```python
import numpy as np
from tshue import segment

rng = np.random.default_rng(0)
t = np.arange(1500)
idle, run, fast = 0 * t, np.sin(2 * np.pi * t / 60), 2 * np.sin(2 * np.pi * t / 25)
x = np.concatenate([idle, run, idle, fast]) + 0.1 * rng.normal(size=6000)

r = segment(x)
r.change_points     # [1500, 3006, 4500]
r.states            # [0, 1, 0, 2]: the second idle period is state 0 again
r.labels            # the state of each of the 6000 time points
r.plot(x)           # the figure below
```

![The output of r.plot(x): the signal, and below it one row for each of the three states.](assets/quickstart.png)

`plot` needs matplotlib, which `pip install "tshue[plot]"` adds. In a script, call `plt.show()` or `plt.savefig("states.png")` after it.

For a table, pass the numeric columns in time order. The plot takes the channel names from the columns and the time axis from the index:

```python
X = df[["pressure", "current"]]
r = segment(X)
r.plot(X)
df["state"] = r.labels
```

The [notebook](https://colab.research.google.com/github/Mellon-Inc/HUE/blob/main/examples/quickstart.ipynb) runs both cases in the browser.

## Method

![Above, the picks of the quick start series: arcs join times that look alike. Below, four ways to split the series with their code lengths. The split of HUE is the shortest.](assets/method.png)

*The series of the quick start. Above: some of the picks at one time scale. Below: the code length L of four ways to split the series.*

HUE starts from the times that look alike. If two times are in the same state, they should resemble each other, so every time picks the time that looks most like it. HUE then looks for the states that make the list of picks shortest to write down. In the example, the two idle periods pick each other, so giving them one state is shorter (1,793) than giving each its own (1,880).

In detail, HUE divides the series into $m \le 1000$ frames. At each of five time scales, every frame picks its nearest neighbour among the frames that share no samples with it. Let $n_u$ be the number of frames in state $u$, $S_u$ the number of their picks that stay in $u$ (averaged over the scales), $F_u$ the number of admissible pairs inside $u$, and $G_u$ the number of admissible pairs that start in $u$. HUE minimises

$$
L = \frac{1}{\sqrt r}\sum_u \left[ S_u \log\frac{F_u}{n_u} + (n_u - S_u)\log\frac{G_u - F_u}{n_u} + B(S_u,\, n_u - S_u)\right] + c \log m + L_{\text{labels}},
$$

where $c$ is the number of cuts, $L_{\text{labels}}$ is the cost of the segment labels, and $B$ is the cost of learning how often picks stay in the state, under a Beta(1/2, 1/2) prior. Neighbouring frames share samples, so their picks are not independent; $r$ is the number of consecutive frames that do, and the factor $1/\sqrt r$ discounts them.

A pick is cheap to encode when it stays inside a small state. Merging two different states makes both larger and raises the cost, and splitting one state sends picks outside it and also raises the cost. HUE makes no assumption about the distribution of values within a state. The code length is implemented in [`_code.py`](src/tshue/_code.py) and the features in [`_features.py`](src/tshue/_features.py).

## Results

**HUE has the best score on five of seven data sets among methods that run with one fixed setting.** The score is the State Matching Score of TSB-SEG [1]. Higher is better, and 1 is perfect.

| Method | PAMAP2 | ActRecTut | MoCap | PUMP | SKAB | TSSB | Electric drive test |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **HUE** | **0.698** | **0.747** | **0.890** | **0.551** | **0.732** | 0.816 | 0.838 |
| Time2State [8] | 0.497 | 0.690 | 0.837 | 0.294 | 0.437 | 0.457 | **0.906** |
| E2USD [7] | 0.559 | 0.680 | 0.765 | 0.302 | 0.482 | 0.432 | 0.881 |
| CLaP [6] | 0.568 | 0.397 | 0.740 | 0.030 | 0.622 | **0.856** | 0.447 |
| AutoPlait [4] | 0.381 | 0.307 | 0.864 | 0.145 | 0.726 | 0.394 | 0.419 |
| CubeMarker [5] | 0.253 | 0.358 | 0.797 | -0.113 | 0.716 | 0.437 | 0.487 |
| GGS [10] | - | 0.419 | 0.589 | 0.239 | 0.288 | 0.447 | - |
| HDP-HSMM [9] | 0.312 | - | - | - | - | - | 0.763 |

- PAMAP2 [3] and the electric drive test [2] were kept aside until HUE was finished. We ran the methods on them ourselves, except GGS.
- The other five data sets are from TSB-SEG. HUE was developed on half of their series. HUE and CubeMarker were run by us, and the other scores are the published ones [1]. HDP-HSMM has no published score with a fixed setting.
- CLaP is better on TSSB. Time2State and E2USD are better on the electric drive test, where slow drift of the pressure makes HUE split long steps.

[Benchmarks](docs/benchmarks.md) has run times, methods tuned with the ground truth, methods that are given the number of states, such as TICC [11] and Hidalgo [12], and the measurement conditions.

![HUE on one hour of body-worn sensor data. Each activity has a grey bar for the ground truth and green bars for the states found by HUE.](assets/pamap2.png)

*One hour of acceleration at the hand, chest and ankle of one person (PAMAP2 [3], subject 101, 100 Hz). HUE received only the signals. Every activity has its own row: grey is the ground truth, green is HUE, and separate green lines are separate states. HUE recognises that both climbs of the stairs are one state and both descents another. It splits lying and sitting into three states each.*

## API

### `segment(X)`

`X` is an array of shape `(n_times,)` or `(n_times, n_channels)`, evenly sampled. Missing values (NaN) are interpolated linearly. The unit and offset of a channel have no effect on the result, and constant channels are ignored. `segment` returns a `Segmentation`:

| Attribute | Shape | Content |
|:--|:--|:--|
| `labels` | `(n_times,)` | State of every time point |
| `change_points` | `(n_segments - 1,)` | Index of the first time point of every segment but the first |
| `states` | `(n_segments,)` | State of every segment |

States are numbered 0, 1, 2, ... in order of first appearance.

### `Segmentation.plot(X)`

Draws the series `X` that was segmented, with one row for every state below it. Every channel is scaled to its own range. If `X` is a pandas object, its columns name the channels, and an increasing numeric or date index becomes the time axis. Returns the two matplotlib axes, signals and states.

## Limitations

- **Short states in long series are missed.** A series is divided into at most 1,000 frames, and a state needs several of them. With 100,000 samples, one frame covers 100 samples.
- **Some steps between constant levels are missed.** On a staircase of the levels 0, 1, 2 and 3 with noise of 0.1, HUE returned two or three states, not four.
- Series of a few hundred samples can be split where nothing changes. We saw it with pure noise of up to 300 samples, and not with 500 or more.
- States that differ only slightly can receive the same label, and a state that drifts can be split into several.
- On PAMAP2, HUE returns more states than there are: a median of 22, against 13 in the ground truth.
- HUE needs the whole series at once and has no streaming mode.
- Time and memory grow with the number of channels. We have not measured series with more than 10 channels.

## References

1. F. Chavelli, A. Ermshaus, F. Yang, P. Schäfer, J. Paparrizos and P. Boniol. [TSB-SEG: A Systematic Time-Series Segmentation Benchmark](https://github.com/fchavelli/TSB-SEG). NeurIPS Evaluations and Datasets Track, 2026. Results used under CC BY 4.0.
2. Ž. Stržinar, B. Pregelj, J. Petrovčič, I. Škrjanc and G. Dolanc. [Pneumatic Pressure and Electrical Current Time Series in Manufacturing](https://doi.org/10.17632/ypzswhhzh9.3). Mendeley Data, version 3. Described in [Time series insights from the shopfloor](https://doi.org/10.1016/j.dib.2024.110619), Data in Brief 55, 110619, 2024. CC BY 4.0. We joined the segments into continuous series.
3. A. Reiss. [PAMAP2 Physical Activity Monitoring](https://doi.org/10.24432/C5NW2H). UCI Machine Learning Repository. CC BY 4.0. We used the accelerometers of the three sensors.
4. Y. Matsubara, Y. Sakurai and C. Faloutsos. [AutoPlait: Automatic Mining of Co-evolving Time Sequences](https://doi.org/10.1145/2588555.2588556). SIGMOD, 2014.
5. T. Honda, Y. Matsubara, R. Neyama, M. Abe and Y. Sakurai. [Multi-Aspect Mining of Complex Sensor Sequences](https://dm.sanken.osaka-u.ac.jp/~yasushi/publications/cubemarker.pdf). ICDM, 2019. (CubeMarker, run here with each series as a tensor of one user)
6. A. Ermshaus, P. Schäfer and U. Leser. [CLaP - State Detection from Time Series](https://doi.org/10.14778/3772181.3772187). PVLDB 19(1), 2025.
7. Z. Lai, H. Li, D. Zhang, Y. Zhao, W. Qian and C. S. Jensen. [E2Usd: Efficient-yet-effective Unsupervised State Detection for Multivariate Time Series](https://doi.org/10.1145/3589334.3645593). WWW, 2024.
8. C. Wang, K. Wu, T. Zhou and Z. Cai. [Time2State: An Unsupervised Framework for Inferring the Latent States in Time Series Data](https://doi.org/10.1145/3588697). SIGMOD, 2023.
9. M. J. Johnson and A. S. Willsky. Bayesian Nonparametric Hidden Semi-Markov Models. JMLR 14, 2013. (HDP-HSMM)
10. D. Hallac, P. Nystrup and S. Boyd. [Greedy Gaussian Segmentation of Multivariate Time Series](https://doi.org/10.1007/s11634-018-0335-0). Advances in Data Analysis and Classification 13, 2019. (GGS)
11. D. Hallac, S. Vare, S. Boyd and J. Leskovec. [Toeplitz Inverse Covariance-Based Clustering of Multivariate Time Series Data](https://doi.org/10.1145/3097983.3098060). KDD, 2017. (TICC)
12. M. Allegra, E. Facco, F. Denti, A. Laio and A. Mira. Data segmentation based on the local intrinsic dimension. Scientific Reports 10, 2020. (Hidalgo)
13. A. Dempster, D. F. Schmidt and G. I. Webb. MiniRocket: A Very Fast (Almost) Deterministic Transform for Time Series Classification. KDD, 2021. (the filters used as features)
14. Y. Chen, A. Wiesel, Y. C. Eldar and A. O. Hero. Shrinkage Algorithms for MMSE Covariance Estimation. IEEE Transactions on Signal Processing 58, 2010. (the noise covariance)

## Citation

```bibtex
@software{honda2026hue,
  title  = {{HUE}: Time Series Segmentation into Recurring States},
  author = {Honda, Takato},
  year   = {2026},
  url    = {https://github.com/Mellon-Inc/HUE}
}
```

## License

Apache License 2.0.
