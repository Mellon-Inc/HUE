# HUE

[![PyPI](https://img.shields.io/pypi/v/tshue)](https://pypi.org/project/tshue/)
[![Python](https://img.shields.io/pypi/pyversions/tshue)](https://pypi.org/project/tshue/)
[![CI](https://github.com/Mellon-Inc/HUE/actions/workflows/ci.yml/badge.svg)](https://github.com/Mellon-Inc/HUE/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/HUE/blob/main/examples/quickstart.ipynb)

[English](README.md)

**HUE は、時系列を状態に区切り、同じ状態が再び現れたことを見つけます。** 状態の数、窓の長さ、しきい値を決める必要はありません。

![電動ドライブの検査装置で記録した空気圧と電流、11分半の例。HUE の帯と正解の帯がほぼ重なっている。](assets/hero.png)

*小型の電動ドライブ5台を続けて検査した記録 [2]。HUE には2つの信号だけを与え、HUE は長い2つの工程を毎回見つけました。正解の短い工程21個は、図では1つの色にまとめています。このページの実データの図は、HUE がうまく区切れた系列から選びました。*

次のような場面で使えます。

- 設備のログを工程ごとに区切り、同じ工程を毎回の動作から見つける
- ウェアラブル機器の記録を、歩く、自転車に乗る、階段を上るといった活動ごとに分ける
- 長い記録に、学習データなしで最初のラベルを付ける

HUE の特徴は次の3つです。

- **設定なしで、7データ中5つで1位。** ほかの7手法と比べた結果です（[結果](#結果)）。PAMAP2 では HUE が 0.698、次の手法が 0.568 でした。
- **式は1つ。** 区切りの位置、状態の数、ラベルを、1つの符号長を最小にすることで同時に決めます。
- **CPU で速い。** 9チャンネル、30万点を超える系列の所要時間は、中央値で7秒でした。手法の中身は numpy と numba を使った約500行の Python です。

## 目次

- [クイックスタート](#クイックスタート)
- [手法](#手法)
- [結果](#結果)
- [API](#api)
- [限界](#限界)
- [参考文献](#参考文献)
- [引用](#引用)
- [ライセンス](#ライセンス)

## クイックスタート

```bash
pip install tshue
```

Python 3.10 以上が必要です。初回の実行では内部の計算をコンパイルするため、手元の計算機で約12秒かかりました。2回目からはその結果を再利用します。

```python
import numpy as np
from tshue import segment

rng = np.random.default_rng(0)
t = np.arange(1500)
idle, run, fast = 0 * t, np.sin(2 * np.pi * t / 60), 2 * np.sin(2 * np.pi * t / 25)
x = np.concatenate([idle, run, idle, fast]) + 0.1 * rng.normal(size=6000)

r = segment(x)
r.change_points     # [1500, 3006, 4500]
r.states            # [0, 1, 0, 2]。2回目の停止は、また状態0になる
r.labels            # 6000時刻それぞれの状態
r.plot(x)           # 下の図を描く
```

![r.plot(x) の出力。信号の下に、3つの状態が1行ずつ並ぶ。](assets/quickstart.png)

`plot` には matplotlib が必要です。`pip install "tshue[plot]"` で一緒に入ります。スクリプトで使うときは、続けて `plt.show()` か `plt.savefig("states.png")` を呼びます。

表形式のデータでは、数値の列を時刻の順に渡します。図のチャンネル名には列名を、時間軸にはインデックスを使います。

```python
X = df[["pressure", "current"]]
r = segment(X)
r.plot(X)
df["state"] = r.labels
```

[ノートブック](https://colab.research.google.com/github/Mellon-Inc/HUE/blob/main/examples/quickstart.ipynb)では、1チャンネルと複数チャンネルの例をブラウザで試せます。

## 手法

![上は、クイックスタートの系列で、似た時刻どうしを弧で結んだ図。下は、系列の4通りの分け方と符号長。HUE の分け方が最も短い。](assets/method.png)

*クイックスタートの系列。上は、1つの時間の細かさで選んだ相手の一部。下は、4通りの分け方の符号長 L。*

出発点は、似ている時刻です。同じ状態にある時刻どうしは似ているはずなので、それぞれの時刻が、自分に最もよく似た時刻を1つ選びます。次に、選んだ相手の一覧を最も短く書ける状態の分け方を探します。図の例では、2回の停止が互いを選んでいます。そのため、2回を同じ状態にしたほうが（1,793）、別々の状態にするより（1,880）短く書けます。

詳しくは次のとおりです。HUE は系列を $m \le 1000$ 個のフレームに分けます。5つの時間の細かさそれぞれで、各フレームは、自分とサンプルを共有しないフレームの中から最もよく似た1つを選びます。状態 $u$ のフレーム数を $n_u$、そのうち選んだ相手も $u$ に入る数（5つの細かさの平均）を $S_u$、$u$ の中で選べる組の数を $F_u$、$u$ から選べるすべての組の数を $G_u$ とします。HUE は次の値を最小にします。

$$
L = \frac{1}{\sqrt r}\sum_u \left[ S_u \log\frac{F_u}{n_u} + (n_u - S_u)\log\frac{G_u - F_u}{n_u} + B(S_u,\, n_u - S_u)\right] + c \log m + L_{\text{labels}},
$$

$c$ は区切りの数、$L_{\text{labels}}$ は区間にラベルを付ける費用です。$B$ は、選んだ相手が状態の中に留まる割合を学ぶ費用で、事前分布に Beta(1/2, 1/2) を使います。隣り合うフレームはサンプルを共有するので、選んだ相手は互いに独立ではありません。サンプルを共有する連続したフレームの数が $r$ で、$1/\sqrt r$ はその重複を割り引きます。

選んだ相手が小さな状態の中に留まるほど、短く書けます。違う状態を1つにまとめると、状態が大きくなって費用が増えます。1つの状態を2つに割ると、相手が状態の外に出て、やはり費用が増えます。状態の中の値がどんな分布に従うかは仮定しません。符号長の実装は [`_code.py`](src/tshue/_code.py)、特徴の実装は [`_features.py`](src/tshue/_features.py) にあります。

## 結果

**設定を1つに固定して動かした手法の中で、HUE は7データ中5つで1位です。** 点は、TSB-SEG [1] の State Matching Score です。大きいほどよく、1が満点です。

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

- PAMAP2 [3] と電動ドライブ検査 [2] は、HUE が完成するまで使わずに取っておいたデータです。GGS を除く手法を自社で測りました。
- ほかの5つは TSB-SEG のデータで、系列の半分を HUE の開発に使いました。HUE と CubeMarker は自社測定、ほかの手法は公表値 [1] です。HDP-HSMM には、固定の設定での公表値がありません。
- TSSB では CLaP が上です。電動ドライブ検査では Time2State と E2USD が上で、HUE は空気圧がゆっくりずれると長い工程を分けすぎます。

所要時間、正解を見て設定を選んだ場合の点、TICC [11] や Hidalgo [12] のように状態の数を与える手法の点、測定の条件は、[ベンチマークの詳細（英語）](docs/benchmarks.md)にあります。

![体に付けたセンサーの1時間分のデータに HUE をかけた結果。活動ごとに、灰色の帯が正解、緑の帯が HUE の見つけた状態を示す。](assets/pamap2.png)

*1人の手、胸、足首の加速度1時間分（PAMAP2 [3]、被験者101、100 Hz）。HUE には信号だけを与えました。活動ごとに1行を取り、灰色が正解、緑が HUE の答えです。緑の段が違えば別の状態です。HUE は、2回の階段上りを同じ状態、2回の階段下りを別の1つの状態と答えました。横になる活動と座る活動は、それぞれ3つの状態に分けています。*

## API

### `segment(X)`

`X` は、等間隔に記録した `(n_times,)` または `(n_times, n_channels)` の配列です。欠けた値（NaN）は直線で補います。チャンネルの単位とオフセットは結果に影響せず、値が変わらないチャンネルは使いません。戻り値は `Segmentation` です。

| 属性 | 形 | 内容 |
|:--|:--|:--|
| `labels` | `(n_times,)` | 各時刻の状態 |
| `change_points` | `(n_segments - 1,)` | 2つ目以降の各区間が始まる位置 |
| `states` | `(n_segments,)` | 各区間の状態 |

状態には、初めて現れた順に 0, 1, 2, ... の番号が付きます。

### `Segmentation.plot(X)`

分割した系列 `X` を描き、その下に状態を1行ずつ並べます。各チャンネルの縦軸は、それぞれの最小値と最大値に合わせます。`X` が pandas のデータなら、列名をチャンネル名に使います。インデックスが増えていく数値か日時なら、時間軸に使います。戻り値は matplotlib の2つの軸（信号と状態）です。

## 限界

- **長い系列の中の短い状態は見落とします。** 系列は最大1,000フレームに分けられ、1つの状態には数フレームが必要です。10万点の系列では、1フレームが100点になります。
- **一定の値が階段状に変わる信号では、段差を見落とすことがあります。** 値が 0、1、2、3 と変わり、雑音が 0.1 の信号で、4つの状態を2つか3つと答えました。
- 数百点の短い系列では、変化のないところで区切ることがあります。雑音だけの系列で試すと、300点までは区切ることがあり、500点以上ではありませんでした。
- 違いの小さい状態に同じラベルが付くことがあります。値が少しずつずれていく状態は、複数に分かれることがあります。
- PAMAP2 では、正解の13状態に対して22状態を返します（中央値）。
- 系列全体が必要です。データが届くたびに処理する使い方には対応していません。
- 時間とメモリはチャンネル数とともに増えます。10チャンネルを超える系列では測っていません。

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
