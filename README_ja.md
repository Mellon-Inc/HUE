<div align="center">

# HUE

**HUE は、時系列を状態ごとに分割し、繰り返し現れる状態を見つけます。**<br>
状態数、ウィンドウ幅、しきい値を指定する必要はありません。

[![PyPI](https://img.shields.io/pypi/v/tshue)](https://pypi.org/project/tshue/)
[![Python](https://img.shields.io/pypi/pyversions/tshue)](https://pypi.org/project/tshue/)
[![Downloads](https://static.pepy.tech/personalized-badge/tshue?period=total&units=INTERNATIONAL_SYSTEM&left_color=GRAY&right_color=RED&left_text=downloads)](https://pepy.tech/projects/tshue)
[![CI](https://github.com/Mellon-Inc/HUE/actions/workflows/ci.yml/badge.svg)](https://github.com/Mellon-Inc/HUE/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/HUE/blob/main/examples/quickstart.ipynb)

[English](README.md)

</div>

![装着型センサーの1時間のデータに HUE を適用した結果。行動ごとに、灰色が正解ラベル、緑が HUE の推定した状態。](assets/pamap2.png)

手、胸、足首にセンサーを装着した1人の、1時間のデータです（PAMAP2 [3]）。HUE への入力は信号だけです。HUE は、2回の階段の上りを同じ状態、2回の下りを別の1つの状態と推定しました。横になっている区間と座っている区間は、それぞれ3つの状態に分かれました。

- **チューニングなしで、7データセット中5つで1位。** ほかの7手法と比較した結果です（[結果](#結果)）。
- **目的関数は1つ。** 変化点、状態数、ラベルを、1つの符号長の最小化で同時に決めます。
- **CPU で高速。** 9チャンネル、30万点を超える時系列の実行時間は、中央値で7秒でした。手法の実装は numpy と numba を使った約500行の Python です。

設備のログを工程ごとに分割する、ウェアラブルデバイスのデータを行動ごとに分割する、長い時系列に最初のラベルを付ける、といった用途に使えます。学習データは不要です。

## クイックスタート

```bash
pip install tshue
```

Python 3.10 以上が必要です。初回の実行時は内部のループをコンパイルするため、手元の環境で約12秒かかりました。2回目以降はコンパイル済みのコードを再利用します。

```python
import numpy as np
from tshue import segment

rng = np.random.default_rng(0)
t = np.arange(1500)
idle, run, fast = 0 * t, np.sin(2 * np.pi * t / 60), 2 * np.sin(2 * np.pi * t / 25)
x = np.concatenate([idle, run, idle, fast]) + 0.1 * rng.normal(size=6000)

r = segment(x)
r.change_points     # [1500, 3006, 4500]
r.states            # [0, 1, 0, 2]。2回目の停止は、再び状態0
r.labels            # 6000点それぞれの状態
r.plot(x)           # 下の図を描画
```

![r.plot(x) の出力。信号の下に、HUE が推定した3つの状態が1行ずつ並ぶ。](assets/quickstart.png)

`plot` には matplotlib が必要です。`pip install "tshue[plot]"` で一緒にインストールできます。スクリプトでは、続けて `plt.show()` か `plt.savefig("states.png")` を呼びます。

表形式のデータでは、数値の列を時刻順に渡します。図のチャンネル名には列名を、時間軸にはインデックスを使います。

```python
X = df[["pressure", "current"]]
r = segment(X)
r.plot(X)
df["state"] = r.labels
```

[ノートブック](https://colab.research.google.com/github/Mellon-Inc/HUE/blob/main/examples/quickstart.ipynb)では、1チャンネルと多チャンネルの例をブラウザで実行できます。

## 手法

![上は、クイックスタートの時系列で、各時刻とその最近傍を弧で結んだ図。下は、4通りの分割とその符号長。HUE の分割の符号長が最も短い。](assets/method.png)

クイックスタートの時系列を使った例です。上は、ある時間スケールでの最近傍の一部です。下は、4通りの分割の符号長 L です。同じ文字は同じ状態を表します。

同じ状態にある時刻どうしは、波形が似ているはずです。そこで HUE は、まず各時刻について、最もよく似た時刻（最近傍）を1つ選びます。次に、「どの時刻がどの時刻を選んだか」を最も短い符号で記述できる状態の割り当てを探します。図の例では、2回の停止区間が互いを最近傍に選んでいます。そのため、2回を同じ状態にしたときの符号長（1,793）は、別々の状態にしたとき（1,880）より短くなります。

具体的には、時系列を $m \le 1000$ 個のフレームに分割します。5つの時間スケールのそれぞれで、各フレームの最近傍を、サンプルを共有しないフレームの中から1つ選びます。状態 $u$ に属するフレームの数を $n_u$ 、そのうち最近傍も $u$ に属するフレームの数（5つの時間スケールの平均）を $S_u$ とします。また、 $u$ の内部で選択可能なペアの数を $F_u$ 、 $u$ のフレームから選択可能なすべてのペアの数を $G_u$ とします。HUE は次の符号長を最小化します。

$$
L = \frac{1}{\sqrt r}\sum_u \left[ S_u \log\frac{F_u}{n_u} + (n_u - S_u)\log\frac{G_u - F_u}{n_u} + B(S_u, n_u - S_u)\right] + c \log m + L_{\text{labels}},
$$

$c$ は変化点の数、 $L_{\text{labels}}$ はセグメントのラベルを符号化するコストです。 $B$ は、最近傍が同じ状態に属する割合を学習するコストで、事前分布には Beta(1/2, 1/2) を使います。隣り合うフレームはサンプルを共有するため、それぞれの最近傍は互いに独立ではありません。 $r$ はサンプルを共有する連続したフレームの数で、係数 $1/\sqrt r$ によってこの重複を割り引きます。

最近傍が小さな状態の内部に収まるほど、符号長は短くなります。異なる状態を統合すると、状態が大きくなってコストが増えます。1つの状態を2つに分割すると、最近傍が状態の外に出るため、やはりコストが増えます。状態内の値の分布には仮定を置きません。符号長の実装は [`_code.py`](src/tshue/_code.py)、特徴量の実装は [`_features.py`](src/tshue/_features.py) にあります。

## 結果

**ハイパーパラメータを固定した手法の中で、HUE は7データセット中5つで1位です。** スコアは TSB-SEG [1] の State Matching Score（SMS）です。高いほどよく、1が最高です。

| 手法 | PAMAP2 | ActRecTut | MoCap | PUMP | SKAB | TSSB | 電動ドライブ検査 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **HUE** | **0.698** | **0.747** | **0.890** | **0.551** | **0.732** | 0.816 | 0.838 |
| Time2State [8] | 0.497 | 0.690 | 0.837 | 0.294 | 0.437 | 0.457 | **0.906** |
| E2USD [7] | 0.559 | 0.680 | 0.765 | 0.302 | 0.482 | 0.432 | 0.881 |
| CLaP [6] | 0.568 | 0.397 | 0.740 | 0.030 | 0.622 | **0.856** | 0.447 |
| AutoPlait [4] | 0.381 | 0.307 | 0.864 | 0.145 | 0.726 | 0.394 | 0.419 |
| CubeMarker [5] | 0.253 | 0.358 | 0.797 | -0.113 | 0.716 | 0.437 | 0.487 |
| GGS [10] | - | 0.419 | 0.589 | 0.239 | 0.288 | 0.447 | - |
| HDP-HSMM [9] | 0.312 | - | - | - | - | - | 0.763 |

- PAMAP2 [3] と電動ドライブ検査 [2] は、HUE が完成するまで開発に使わなかったデータセットです。GGS 以外の手法は、当社で実行して評価しました。
- ほかの5つは TSB-SEG のデータセットで、時系列の半分を HUE の開発に使いました。HUE と CubeMarker は当社で評価した値、ほかの手法は公表値 [1] です。HDP-HSMM には、ハイパーパラメータを固定した公表値がありません。
- TSSB では CLaP のスコアが上です。電動ドライブ検査では Time2State と E2USD が上です。このデータセットでは空気圧がゆっくりドリフトするため、HUE は長い工程を過剰に分割します。

実行時間、正解ラベルを使ってチューニングした場合のスコア、TICC [11] や Hidalgo [12] のように状態数を与える手法のスコア、評価条件は、[ベンチマークの詳細（英語）](docs/benchmarks.md)にあります。

![電動ドライブ検査の11分半のデータに HUE を適用した結果。灰色が正解ラベル、緑が HUE の推定した状態。](assets/drive_test.png)

小型の電動ドライブ5台を続けて検査したデータです（電動ドライブ検査 [2]）。HUE は、長い2つの工程を5台すべてで検出しました。一番上の行は、正解ラベルのうち短い工程21個をまとめたものです。短い工程は10か所に現れ、HUE はそのうち2か所を検出できませんでした。この時系列と冒頭の時系列は、HUE がうまく分割できたものから選びました。SMS は 0.900 と 0.869 です。

## API

### `segment(X)`

`X` は、等間隔でサンプリングした `(n_times,)` または `(n_times, n_channels)` の配列です。欠損値（NaN）は線形補間します。チャンネルの単位とオフセットは結果に影響しません。値が一定のチャンネルは無視します。戻り値は `Segmentation` です。

| 属性 | 形状 | 内容 |
|:--|:--|:--|
| `labels` | `(n_times,)` | 各時刻の状態 |
| `change_points` | `(n_segments - 1,)` | 2つ目以降の各セグメントの開始位置 |
| `states` | `(n_segments,)` | 各セグメントの状態 |

状態には、出現順に 0, 1, 2, ... の番号が付きます。

### `Segmentation.plot(X)`

分割した時系列 `X` を描画し、その下に状態を1行ずつ並べます。各チャンネルの縦軸は、それぞれの最小値と最大値に合わせます。欠損値の区間は直線で結びます。`X` が pandas のデータなら、列名がチャンネル名になります。インデックスが単調に増える数値か日時なら、時間軸に使います。戻り値は matplotlib の2つの Axes（信号と状態）です。

## 制限事項

- **長い時系列に含まれる短い状態は検出できません。** 時系列は最大1,000フレームに分割され、1つの状態には数フレームが必要です。10万点の時系列では、1フレームが100点になります。
- **一定の値が階段状に変わる信号では、変化点を見落とすことがあります。** 値が 0、1、2、3 と変わり、ノイズの標準偏差が 0.1 の信号で、4つの状態を2つか3つと推定しました。
- 数百点の短い時系列では、変化のない箇所で分割することがあります。ノイズだけの時系列で試したところ、300点までは分割することがあり、500点以上では分割しませんでした。
- 差の小さい状態には、同じラベルが付くことがあります。値がドリフトする状態は、複数の状態に分かれることがあります。
- PAMAP2 では状態数を多く推定します。正解の13状態に対して、中央値で22状態でした。
- 時系列全体を入力する必要があります。ストリーミング処理には対応していません。
- 実行時間とメモリ使用量は、チャンネル数とともに増えます。10チャンネルを超える時系列では評価していません。

## 参考文献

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

## 引用

```bibtex
@software{honda2026hue,
  title  = {{HUE}: Time Series Segmentation into Recurring States},
  author = {Honda, Takato},
  year   = {2026},
  url    = {https://github.com/Mellon-Inc/HUE}
}
```

## ライセンス

Apache License 2.0
