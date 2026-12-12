"""Chronological, finite-horizon online SALAD allocation with DINOv2 margins."""
from collections import deque
import hashlib
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from .budget_pareto import read, SRC

OUT = Path("results/online_budget")
GATE = "top1_top2_margin"
BUDGETS = tuple(range(10, 100, 10))
WINDOW = 64


def thresholds():
    return {round(float(r["target_rate"])*100): float(r["threshold"])
            for r in read(SRC / "thresholds.csv") if r["first_stage"] == "dinov2"
            and r["experiment"] == "pooled" and r["policy"] == GATE}


class MarginBudget:
    """Spend a fixed quota over a known number of future arrivals, without future scores."""
    def __init__(self, length, pct, prior):
        if length <= 0 or pct not in BUDGETS:
            raise ValueError("Invalid horizon or budget")
        self.left = length
        self.quota = length*pct//100
        self.history = deque((prior[b] for b in BUDGETS), maxlen=WINDOW)

    def step(self, score):
        if not self.left:
            raise ValueError("Sequence finished")
        self.cut = None
        if self.quota in (0, self.left):
            call = bool(self.quota)
            self.mode = "must_call" if call else "exhausted"
        else:
            past = sorted(self.history)
            pos = (len(past)-1)*self.quota/self.left
            i = int(pos)
            self.cut = past[i] + (pos-i)*(past[i+1]-past[i])
            call = score < self.cut
            self.mode = "quantile"
        self.history.append(score)
        self.left -= 1
        self.quota -= int(call)
        return call


def run():
    import torch
    from . import adaptive, gardens_point, nordland
    from .image_archive import verify_archive
    from .benchmark import write_table

    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_name()
    if "T4" not in gpu:
        raise RuntimeError("Requires T4")
    OUT.mkdir(parents=True, exist_ok=True)
    prior = thresholds()
    rng = Random(42)
    engine = adaptive.OnlineRetrieval("cuda", None, first_stage="dinov2")
    rows = []
    for dataset, split, pairs, bounds in (
        (nordland, "nordland_test", nordland.NL_EXPERIMENTS, nordland.ROUTE_SPLITS["test"]),
        (gardens_point, "gardens_point_external", gardens_point.GP_EXPERIMENTS, slice(None)),
    ):
        verify_archive(dataset.DEFAULT_ARCHIVE, dataset.ORIGINAL_ARCHIVE_MD5)
        with ZipFile(dataset.DEFAULT_ARCHIVE) as archive:
            for case in adaptive.experiment_cases(archive, dataset, split, pairs, bounds):
                banks = {name: engine.bank(archive, case, name) for name in engine.encoders}
                frames = sorted(case.queries, key=lambda f: f.number)
                n = len(frames)
                warm = MarginBudget(n, 50, prior)
                for f in frames[:adaptive.WARMUP]:
                    payload = archive.read(f.member)
                    engine.infer(payload, banks, GATE, threshold=2.)
                    engine.infer(payload, banks, GATE, controller=warm)
                controls = {b: MarginBudget(n, b, prior) for b in BUDGETS}
                tasks = [(p, b) for p in ("fixed", "online") for b in BUDGETS]
                tasks.extend([("always_dinov2", 0), ("always_salad", 100)])
                print(case.experiment, "start", n, flush=True)
                for pos, f in enumerate(frames, 1):
                    payload = archive.read(f.member)
                    rng.shuffle(tasks)
                    for slot, (p, b) in enumerate(tasks, 1):
                        ctl = controls[b] if p == "online" else None
                        cut = prior[b] if p == "fixed" else None
                        first, second, score, elapsed = engine.infer(
                            payload, banks, p if p.startswith("always") else GATE,
                            threshold=cut, controller=ctl)
                        pred = first if second is None else second
                        rows.append(dict(experiment=case.experiment, split=split, position=pos,
                                         query_frame=f.number, slot=slot, policy=p, budget_pct=b,
                                         margin=score, threshold=ctl.cut if ctl else cut,
                                         mode=ctl.mode if ctl else p, quota_left=ctl.quota if ctl else None,
                                         first_frame=first, salad_frame=second, predicted_frame=pred,
                                         salad_called=int(second is not None), correct=int(abs(pred-f.number)<=2),
                                         latency_ms=elapsed))
                    if pos % 100 == 0 or pos == n:
                        print(case.experiment, pos, "/", n, flush=True)
                assert all(c.left == c.quota == 0 for c in controls.values())
                write_table(OUT / "per_query.csv", rows)
    protocol = dict(gpu=gpu, torch=str(torch.__version__), cuda=torch.version.cuda, seed=42,
                    models={name: enc.provenance for name, enc in engine.encoders.items()},
                    reference_builds=engine.reference_builds, tolerance=2, window=WINDOW, thresholds=prior,
                    threshold_sha256=hashlib.sha256((SRC/"thresholds.csv").read_bytes()).hexdigest(),
                    order="Chronological within each stream. Shuffle all 20 policies per query. Reset per stream.",
                    control="Past 64 margins seeded with nine validation deciles. Linear quantile at remaining "
                            "quota / remaining queries. Force or block at boundaries. Known length.",
                    timing="One T4 inference per query and policy including decode, routing and CUDA sync. "
                           "Excludes ZIP read, gallery, load and eight warmup frames. No prefetch or queue.")
    (OUT/"protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import torch
    with torch.inference_mode():
        run()
