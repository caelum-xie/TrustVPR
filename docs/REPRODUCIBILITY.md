# Reproducing TrustVPR v0.3

Run commands from the repository root. Choose the first workflow to verify the
published decision policy. The second workflow is for rebuilding image-level
experiments with separately acquired inputs.

## 1. Replay the published results

Python 3.11+ is sufficient. The archive was tested with Python 3.14.

```bash
python -m trustvpr.v03
python -m unittest discover -s tests -p "test_v03.py"
```

The [configuration](../configs/v0.3.json) records the primary operating point,
budget sweep, search parameters, six source-only decile sets, scene mapping
and SHA-256 of [replay.csv](../results/exp42/replay.csv). Each row holds a
scene, zero-based stream index and three space-delimited vectors in SALAD rank
order. The vectors contain ten cosines, ten fundamental-matrix inlier counts
and ten risk labels. The evaluator reads labels only after choosing a rank.
Query order matters for quota updates.

The default 60% row should read **92.268% R@1, 0.4082 risk, 59.914% calls,
3.8909 pairs, 67 corrected, 10 harmed**. Compare `scope=macro10` and
`method=fixed8` in [EXP-42](../results/exp42/main.csv). The replay adds a
zero-call SALAD row. The unit test checks ten nonzero budgets and per-scene
quotas, ranks and accuracy. This workflow cannot recover pixel-level matches,
alternate feature extractors or wall-clock measurements.

### Decision protocol

- **Evaluation.** Nordland NL1/NL2, Gardens Point GP1/GP2/GP3, Oxford Day/Night,
  Corridor, KITTI and Tokyo form six groups. EXP-42 holds out the entire
  current family when computing the margin deciles. These cuts apply to the
  archived scenes. A new dataset requires a source-only prior fixed before
  evaluation. Tokyo, KITTI and GP3 guided the search design. The strict five
  exclude those three and the other two Gardens Point scenes.
- **Query budget.** For a scene of N queries and fraction b, reserve floor(Nb)
  calls. Interpolate the negative top-two cosine gap against the reversed,
  negated source deciles at quantiles 0.1 to 0.9. Outside the range, use 0 or 1.
  Start price at 1 − b. Call if priority reaches price, subject to remaining
  quota. Force a call when remaining slots equal remaining queries. Add
  0.05 × (call − b) to the price after every decision.
- **Geometry.** Use grayscale with long side 640, dimensions rounded to multiples
  of eight, up to 512 SuperPoint keypoints, LightGlue with flash disabled,
  width confidence −1 and depth confidence 0.95. Use OpenCV FM_RANSAC with
  3 px tolerance, 0.99 confidence and 500 iterations. Fewer than eight
  matches or an invalid fit yields zero support.
- **Prefix and final rank.** Score with log(1 + support) + λ × cosine.
  Retain the first maximum. Revert a replacement unless its support is ≥8
  and exceeds the first candidate by ≥3. During search use λ=10. From depth
  five, stop if the guarded leader has ≥16 inliers and a lead ≥log(1.5),
  or its score reaches the next cosine term plus log(1 + estimated support).
  Estimate support by clipping three times the largest observed count to
  [32, 512]. This is a heuristic. Stop at ten regardless. Apply λ=8 and the
  same replacement guard to the observed prefix. EXP-43 vetoes are disabled.
- **Metrics.** Risk takes values 0, 1, 3, 10 in successive distance bands
  with inclusive upper limits of 2, 5, 20 frames or 25, 50, 200 metres.
  A hit has risk zero. Compare each decision with SALAD rank one. Macro
  means weight scenes equally, including uncalled queries at zero local cost.
  Counts sum over queries. The [paired intervals](../results/exp42/contrasts.csv)
  reuse within-scene block draws for both policies. In EXP-42 main.csv,
  `gain_pp` compares with fixed10 at the same budget. It does not measure
  improvement over SALAD.

## 2. Image-level research environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests
```

PowerShell activation uses `.venv\Scripts\Activate.ps1`. Tests for missing
research artifacts or compiled solvers may skip. EXP-29/30 have optional
.NET 10 projects under `trustvpr/exp29_solver` and `trustvpr/exp30_solver`.
The research requirements give package constraints. The
[measurement manifest](../results/exp40/frozen.json) records CPU versions and
source hashes. Exact numerical agreement can depend on those versions.

For a standalone image smoke test, place [GardensPointWalking.zip](https://zenodo.org/records/4590133)
in `data/` without unpacking it. Pixel and HOG need only `requirements.txt`.

```bash
python -m trustvpr.benchmark --experiment GP2 --method pixel
python -m trustvpr.benchmark --experiment GP2 --method hog
```

### Inputs for the historical ten-scene pipeline

The following is a dependency map for maintainers. A clean clone lacks the
original data packs, prior predictions and bootstrap draws. Acquire datasets
under their respective terms and regenerate intermediate results in a separate
working copy before running these stages. Some scripts overwrite result tables.

| Inputs | Preparation |
|---|---|
| Gardens Point and [Nordland-Part-2020](https://zenodo.org/records/4016653) | Keep `data/GardensPointWalking.zip` and `data/nordland-part-2020.zip`. Rebuild the original sequence caches under `data/features/salad/` with [benchmark.py](../trustvpr/benchmark.py). Preserve contiguous Nordland splits and buffers. |
| Corridor and Oxford | See [Corridor](../trustvpr/corridor_fetch.py) and [Oxford](../trustvpr/oxford_fetch.py). The [EXP-17 pack](../trustvpr/deploy_pack.py) supplies `data/deploy17/frames.zip` with ordered scenes. The shared [source iterator](../trustvpr/exp28_extract.py) also opens `data/exit18/train.zip`. |
| KITTI and Tokyo | Restore `data/kitti20/official/` and `data/tokyo21/tokyo.zip`, with EXP-20/21 manifests from [KITTI](../trustvpr/exp20_kitti.py) and [Tokyo](../trustvpr/exp21_tokyo.py). The first 300 and 35 entries respectively form the galleries. |
| Parity and uncertainty | EXP-35 checks `results/exp19/features.npz`, `results/exp20/kitti.npz`, `results/exp21/tokyo.npz` and `results/exp21/queries.csv.gz`. [EXP-28 control](../trustvpr/exp28_control.py) supplies `data/features/exp28/control_<scene>.npz` for paired intervals. |
| Pretrained assets | [SALAD](../trustvpr/salad.py) pins upstream revisions and SHA-256. Place [LightGlue](https://github.com/cvg/LightGlue) source in `data/models/LightGlue-main/` and SuperPoint / LightGlue weights in `data/weights/lightglue/hub/checkpoints/`. Match the [source and weight digests](../results/exp36/local.json). |

### Execution order after restoring prerequisites

Run each module with `python -m trustvpr.<module>`, from left to right.

| Stage | Modules | Output |
|---|---|---|
| Retrieval | `exp35_extract` → `exp35` → `exp35_report` | Ranked candidates and parity diagnostics |
| Local evidence | `exp36_global` → `exp36_local` → `exp36_report` → `exp37_local` → `exp37_report` | Component timings and development pairs |
| Routing | `exp38` → `exp39` → `exp40_local` → `exp40` | Frozen search logs and ten-scene pairs |
| Fusion | `exp42` → `exp42_report` | Grouped results, contrasts and frontiers |
| Archive verification | `export_v03` → `v03` | Rebuild evidence and check all 25,560 fixed8 decisions against original logs |

The exporter rewrites the replay CSV and configuration deciles and checksum.
Use it only with the full logs. Preserve the pinned files in `.gitattributes`
byte for byte. EXP-40 checks earlier code, weights and candidate hashes.
CPU stage totals combine recorded component costs. For wall-clock spot checks
consult [EXP-42 live measurements](../results/exp42/wall_summary.csv).
Earlier T4 experiments used different pipelines.

[All experiments](../EXPERIMENTS.md) · [Project overview](../README.md)
