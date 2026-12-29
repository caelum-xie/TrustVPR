# Experiment index

## v0.1 · Retrieval and conditional inference

Start with [baselines](trustvpr/benchmark.py), [confidence](trustvpr/confidence.py),
[cascades](results/cascade_compare), [arrival-rate tests](results/gp3_load_sweep),
[online budgets](results/online_budget), [gain routing](results/gain_routing),
[shared inference](results/shared_t4) and [ablations](results/ablation).
The [Chinese introduction](README.zh-CN.md) covers this earlier version.

The links below point to implementation files and selected tables. A source link
can be an analysis step with upstream dependencies. See the
[reproduction guide](docs/REPRODUCIBILITY.md) for execution order.

## v0.2 · Gain prediction and temporal context

| ID | Question | Implementation | Evidence |
|---|---|---|---|
| EXP-01 | Oracle headroom under matched budgets | [source](trustvpr/oracle_gap.py) | [table](results/oracle_gap/summary.csv) |
| EXP-02 | Ranking quality and missed corrections | [source](trustvpr/ranking.py) | [table](results/ranking/summary.csv) |
| EXP-03 | Risk-sensitive routing | [source](trustvpr/risk.py) | [table](results/risk/summary.csv) |
| EXP-04 | Gain estimators and pairwise ranking | [source](trustvpr/estimators.py) | [table](results/estimators/summary_mean.csv) |
| EXP-05 | Feature ablations and transfer | [source](trustvpr/feature_ablation.py) | [table](results/features/selected_mean.csv) |
| EXP-06 | Temporal stress tests | [source](trustvpr/temporal.py) | [table](results/temporal/summary_mean.csv) |
| EXP-07 | Reliability-aware temporal fusion | [source](trustvpr/fusion.py) | [table](results/fusion/summary_mean.csv) |
| EXP-08 | Mixed streams and three-way routing | [source](trustvpr/mixed.py) | [table](results/mixed/summary_mean.csv) |
| EXP-09 | Finite-horizon budget control | [source](trustvpr/horizon.py) | [table](results/horizon/summary.csv) |

## v0.2 · Early exits and deployment

| ID | Question | Implementation | Evidence |
|---|---|---|---|
| EXP-10 | Intermediate exits and computation | [source](trustvpr/early_exit.py) | [table](results/early_exit/macro.csv) |
| EXP-11 | Distilled CLS exits | [source](trustvpr/distill.py) | [table](results/distill/summary.csv) |
| EXP-12 | Spatial pooling and dual exits | [source](trustvpr/spatial.py) | [table](results/spatial/selected.csv) |
| EXP-13 | Gain-aware layer-10 routing | [source](trustvpr/spatial_gain.py) | [table](results/spatial_gain/summary.csv) |
| EXP-14 | Blocked cross-fitting and supervision | [source](trustvpr/crossfit.py) | [table](results/crossfit/selected.csv) |
| EXP-15 | Robust pair construction | [source](trustvpr/robust_rank.py) | [table](results/robust_rank/summary.csv) |
| EXP-16 | Independent transfer evaluation | [source](trustvpr/independent_audit.py) | [table](results/independent/summary.csv) |
| EXP-17 | Native-resolution deployment | [source](trustvpr/deploy_audit.py) | [table](results/deploy17/macro.csv) |
| EXP-18 | Multi-layer exits at 322 px | [source](trustvpr/exit18_diagnostics.py) | [table](results/exit18/macro.csv) |

## v0.2 · Transfer and calibration

| ID | Question | Implementation | Evidence |
|---|---|---|---|
| EXP-19 | Source supervision and domain shift | [source](trustvpr/exp19.py) | [table](results/exp19/macro.csv) |
| EXP-20 | Correction and harm decomposition | [source](trustvpr/exp20_eval.py) | [table](results/exp20/macro.csv) |
| EXP-21 | Monotone calibration and budget-aware ranking | [source](trustvpr/exp21_eval.py) | [table](results/exp21/macro.csv) |
| EXP-22 | Safety constraints and non-inferiority | [source](trustvpr/exp22_eval.py) | [table](results/exp22/noninferiority.csv) |

## v0.2 · Constrained swaps

| ID | Question | Implementation | Evidence |
|---|---|---|---|
| EXP-23 | Safe swap oracle | [source](trustvpr/exp23.py) | [table](results/exp23/macro.csv) |
| EXP-24 | Bidirectional swap prediction | [source](trustvpr/exp24.py) | [table](results/exp24/macro.csv) |
| EXP-25 | Bounded waiting and local oracle | [source](trustvpr/exp25.py) | [table](results/exp25/main.csv) |
| EXP-26 | Direct swap classification | [source](trustvpr/exp26.py) | [table](results/exp26/main.csv) |
| EXP-27 | Asymmetric costs and hard positives | [source](trustvpr/exp27.py) | [table](results/exp27/main.csv) |
| EXP-28 | Feature separability | [source](trustvpr/exp28_eval.py) | [table](results/exp28/main.csv) |
| EXP-29 | Risk filters and executable swaps | [source](trustvpr/exp29.py) | [table](results/exp29/main.csv) |
| EXP-30 | Opportunity cost and optimal stopping | [source](trustvpr/exp30.py) | [table](results/exp30/main.csv) |

## v0.2 · Reliability

| ID | Question | Implementation | Evidence |
|---|---|---|---|
| EXP-31 | Three-class decision calibration | [source](trustvpr/exp31.py) | [table](results/exp31/main.csv) |
| EXP-32 | Proposal selection bias | [source](trustvpr/exp32.py) | [table](results/exp32/main.csv) |
| EXP-33 | Unlabeled drift adaptation | [source](trustvpr/exp33.py) | [table](results/exp33/main.csv) |
| EXP-34 | Decision-level reliability | [source](trustvpr/exp34.py) | [table](results/exp34/main.csv) |

## v0.3 · Selective geometric reranking

| ID | Question | Implementation | Evidence |
|---|---|---|---|
| EXP-35 | Candidate recall and oracle headroom | [source](trustvpr/exp35.py) | [table](results/exp35/summary.csv) |
| EXP-36 | Local matching and geometry baselines | [source](trustvpr/exp36_local.py) | [table](results/exp36/main.csv) |
| EXP-37 | Resolution, keypoints and geometric models | [source](trustvpr/exp37_local.py) | [table](results/exp37/main.csv) |
| EXP-38 | Query routing and fixed stopping | [source](trustvpr/exp38.py) | [table](results/exp38/main.csv) |
| EXP-39 | Dynamic prefix search and replacement guards | [source](trustvpr/exp39.py) | [table](results/exp39/main.csv) |
| EXP-40 | Frozen search transfer to seven additional scenes | [source](trustvpr/exp40.py) | [table](results/exp40/main.csv) |
| EXP-41 | Failure diagnosis and stage oracles | [source](trustvpr/exp41.py) | [table](results/exp41/summary.csv) |
| EXP-42 | Grouped fusion comparison and fixed8 replay | [source](trustvpr/exp42.py) | [table](results/exp42/main.csv) |
| EXP-43 | Spatial reliability and vetoes | [source](trustvpr/exp43.py) | [table](results/exp43/main.csv) |
