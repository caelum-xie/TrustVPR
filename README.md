# TrustVPR

**Budgeted visual place recognition with selective geometric reranking**

[Reproduce the results](docs/REPRODUCIBILITY.md) · [Experiment index](EXPERIMENTS.md) · [Frozen configuration](configs/v0.3.json) · [Results by scene](results/exp42/main.csv)

TrustVPR studies two decisions in visual place recognition. Which queries need local verification? For each of those queries, how many candidates are worth matching?

On **2,556 queries across ten scenes**, the default policy raises scene-average Recall@1 from **89.38% to 92.27%**. It evaluates **3.89 local pairs per query** on average, 61.1% fewer than matching all ten candidates. It corrects 67 errors and introduces 10.

## Try the frozen policy

Run the following from a clean checkout with Python 3.11 or later. The replay uses the standard library and [compact candidate evidence](results/exp42/replay.csv). It needs no images, model downloads or GPU.

```bash
git clone https://github.com/caelum-xie/TrustVPR.git
cd TrustVPR
python -m trustvpr.v03
python -m unittest discover -s tests -p "test_v03.py"
```

The replay makes routing, stopping and replacement decisions from recorded scores. It reproduces recognition and matching counts. Image extraction and hardware timing require a separate run.

## How it works

1. **Retrieve.** SALAD embeds a 322 × 322 image and retrieves ten candidates by cosine similarity.
2. **Allocate verification.** A narrow gap between the first two scores raises priority. An online controller tracks a fixed quota over a known query stream.
3. **Stop matching.** SuperPoint and LightGlue supply correspondences. Fundamental-matrix RANSAC counts inliers. The [balanced5 search](trustvpr/exp39.py) checks at least five candidates and can stop when the leader is convincing or the next candidate looks unlikely to win.
4. **Rerank.** For the inspected prefix, [fixed8](trustvpr/exp42.py) scores each candidate with `log(1 + inliers) + 8 × cosine`. Replacing the original leader requires at least eight inliers and at least three more than the leader.

## Accuracy and matching cost

| Policy | Actual calls | Pairs/query | Recall@1 ↑ | Risk ↓ | Fixed / harmed |
|---|---:|---:|---:|---:|---:|
| SALAD only | 0% | 0.00 | 89.38% | 0.5212 | 0 / 0 |
| 30% budget | 29.93% | 1.98 | 91.42% | 0.4480 | 46 / 3 |
| **60% budget** | **59.91%** | **3.89** | **92.27%** | **0.4082** | **67 / 10** |
| 70% budget | 69.90% | 4.51 | 92.35% | 0.4036 | 70 / 12 |
| 90% budget | 89.87% | 5.66 | 92.57% | 0.4004 | 75 / 13 |
| Verify every query with early stopping | 100% | 6.20 | 92.67% | 0.3994 | 77 / 13 |

Rates, pair counts and risk give each scene equal weight. Corrections and harms are totals. The 100% row still uses early stopping. The [full budget sweep](results/exp42/main.csv) includes per-scene outcomes, with [paired comparisons](results/exp42/contrasts.csv) against other fusion rules.

![EXP-42 accuracy and risk versus measured component costs](results/exp42/pareto.png)

**Scope.** These ten scenes span six dataset families. Tokyo uses a 35-image reference subset. The operating point was selected after examining these experiments. Group-held-out calibration reduces leakage within the evaluation, but independent large-gallery confirmation remains open. The latency plots combine CPU component measurements. Pair savings alone cannot establish GPU speedup.

## Research archive

- **v0.1** — [Retrieval baselines](trustvpr/benchmark.py), confidence estimation, cascades and [shared-backbone timing](results/shared_t4).
- **v0.2 · EXP-01–34** — [Oracle gaps](results/oracle_gap/summary.csv), gain prediction, early exits and constrained allocation.
- **v0.3 · EXP-35–43** — [Candidate headroom](results/exp35/summary.csv), [search transfer](results/exp40/main.csv), [failure attribution](results/exp41/types.csv) and selective reranking. The [spatial veto experiment](results/exp43/main.csv) remains an ablation. At 70% it prevented three harms but lost six corrections.

The [experiment index](EXPERIMENTS.md) links each experiment to its implementation and results. Raw datasets, pretrained weights, private coursework and large intermediate caches stay outside Git.
