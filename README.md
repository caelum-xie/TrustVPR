# TrustVPR

**Budget-constrained visual place recognition with selective SALAD aggregation**

[Method](#method) · [Results](#results) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Experiment guide (Chinese)](README.zh-CN.md)

If only half the frames on a route can use full SALAD aggregation, which frames should get it? A small gap between the top two matches signals uncertainty. It tells us little about whether a second prediction will fix the mistake. TrustVPR estimates the expected improvement for each frame and allocates a fixed number of aggregation calls as queries arrive.

## Method

```mermaid
flowchart LR
    Q[Query image] --> V[ViT-B/14]
    V --> G[Global retrieval]
    G --> D{Expected gain and remaining quota}
    D -->|Skip| R[Global match]
    D -->|Aggregate| S[SALAD retrieval]
    V -->|Reuse patch tokens| S
    S --> F[Refined match]
```

1. **Retrieve once.** The [shared backbone](trustvpr/shared_t4.py) produces a 256-dimensional global descriptor and patch tokens. The descriptor supplies the first ranking. The tokens remain available for local aggregation.
2. **Estimate the value of switching.** A [logistic regression model](trustvpr/gain_routing.py) uses retrieval scores to predict three outcomes. Full aggregation can correct a miss, preserve the hit or miss status, or turn a hit into a miss. The routing score is the expected change in Recall@1.

$$
G(x) = P(\text{miss becomes hit} \mid x) - P(\text{hit becomes miss} \mid x)
$$

3. **Spend the quota online.** For a known sequence length $N$ and budget fraction $b$, the [controller](trustvpr/online_budget.py) allocates $\lfloor Nb \rfloor$ calls using the current score, up to 64 past scores and the remaining quota. Each selected query reuses its patch tokens and returns the SALAD match.

The quota applies to the entire sequence. Calls can cluster in a difficult stretch, so this policy provides no per-window latency guarantee.

## Results

**At a 50% quota, feature reuse saved 5.01 ms per query on both benchmarks** compared with running the same ViT-B/14 again on selected frames. Both paths made identical routing decisions and returned identical matches.

| Inference policy | Full aggregation | Nordland R@1 | Mean latency | Gardens Point R@1 | Mean latency |
|:---|---:|---:|---:|---:|---:|
| ViT-S/14 → SALAD, gain gate | 50% | 74.71% | 31.08 ms | 85.67% | 28.96 ms |
| ViT-B/14 recomputed, gain gate | 50% | 94.26% | 28.42 ms | 84.67% | 24.94 ms |
| Shared ViT-B/14, margin gate | 50% | 94.41% | 23.29 ms | 82.33% | 19.82 ms |
| **Shared ViT-B/14, gain gate** | **50%** | **94.26%** | **23.41 ms** | **84.67%** | **19.93 ms** |
| Always run SALAD | 100% | 99.26% | 23.77 ms | 92.83% | 21.08 ms |

The gain gate recovered 14 more matches than the shared margin gate on Gardens Point and lost one on Nordland. If accuracy is the priority and calls are unrestricted, full SALAD is the better choice here. Halving the number of aggregations still leaves the backbone cost on every query.

**Timing protocol.** We interleaved 28 configurations on one NVIDIA Tesla T4 across 680 held-out Nordland queries and 600 Gardens Point queries. Latency covers image decoding through synchronized prediction, including routing. It excludes archive reads, index construction, warm-up and queueing. We measured 20%, 50% and 80% budgets directly. The other six budgets use sequential replay for accuracy and call counts only.

[Per-query measurements](results/ablation/per_query.csv) · [All budgets](results/ablation/summary.csv) · [Paired comparisons and confidence intervals](results/ablation/contrasts.csv) · [Measurement protocol](results/ablation/protocol.json)

## Quick start

### Rebuild the ablation report

Use Python 3.11 or newer. The repository includes the recorded measurements, so this analysis requires no GPU, image archives or pretrained weights.

```bash
git clone https://github.com/caelum-xie/TrustVPR.git
cd TrustVPR
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests
python -m trustvpr.ablation_report
```

On Windows PowerShell, replace the activation command with `.venv\Scripts\Activate.ps1`. The final command validates the runs and rebuilds the [ablation tables and figure](results/ablation). Tests requiring local SALAD source files may be skipped on a fresh clone.

### Run a baseline

Download [GardensPointWalking.zip](https://zenodo.org/records/4590133) into `data/` and leave it compressed. For Pixel and HOG alone, `requirements.txt` contains all required dependencies.

```bash
python -m trustvpr.benchmark --experiment GP2 --method pixel
python -m trustvpr.benchmark --experiment GP2 --method hog
```

## Benchmarks

| Dataset | Evaluation | Archive under `data/` |
|:---|:---|:---|
| [Gardens Point](https://zenodo.org/records/4590133) | GP1–GP3, external evaluation across viewpoint and lighting changes | `GardensPointWalking.zip` |
| [Nordland-Part-2020](https://zenodo.org/records/4016653) | NL1 and NL2, summer–winter retrieval in both directions | `nordland-part-2020.zip` |

A query counts as a hit if any of the first $K$ retrieved frames lies within **±2 frames** of its aligned reference. Nordland uses contiguous 60/20/20 train, validation and test segments with buffers. We fit the routing models and select thresholds on the training and validation segments, then freeze them before evaluation on the test segment and Gardens Point.

## Explore the implementation

| Research question | Code and evidence |
|:---|:---|
| How do Pixel, HOG, ResNet18, DINOv2 and SALAD compare? | [Benchmark runner](trustvpr/benchmark.py) · [Baseline results](results/week4/figures/01_baselines.png) |
| Which queries benefit from a second prediction? | [Gain estimation](trustvpr/gain_routing.py) · [Fitted models](results/gain_routing/models.json) · [Equal-budget comparisons](results/gain_routing/comparison.csv) |
| How much does each component contribute? | [Factorial experiment](trustvpr/ablation.py) · [Analysis](trustvpr/ablation_report.py) · [Factor effects](results/ablation/factorial.csv) |
| Where does routing fail? | [Failure analysis](results/week4/report.md) · [Figures](results/week4/figures) |

The [Chinese experiment guide](README.zh-CN.md) covers feature extraction, GPU profiling and reproduction commands. Dataset archives, pretrained weights and galleries containing source images are excluded. Consult the original terms for [DINOv2](https://github.com/facebookresearch/dinov2), [SALAD](https://github.com/serizba/salad) and the linked datasets before use.
