"""Interleaved T4 benchmark of the frozen net-gain gate, margin and direct SALAD."""
import hashlib
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns
from zipfile import ZipFile

import torch

from . import adaptive, gardens_point, nordland
from .benchmark import write_table
from .gain_routing import PriorityBudget
from .image_archive import verify_archive, decode_image
from .online_budget import BUDGETS, GATE, MarginBudget, thresholds, SRC

OUT = Path("results/gain_t4")
MODEL = Path("results/gain_routing/models.json")
POLICY = {"gain":"learned_priority","margin":GATE,"salad":"always_salad"}
REPEATS = 6


def controllers(n, budgets, model, prior):
    return {(p,b):PriorityBudget(model,n,b) if p=="gain" else MarginBudget(n,b,prior)
            for p in ("gain","margin") for b in budgets}


def gate_only(engine, bank, frames, archive, model, prior, exp):
    """Use the same ready GPU similarity vector for each pair. No forward in the timer."""
    states = [controllers(len(frames), [50], model, prior) for _ in range(REPEATS)]
    rows = []
    for i, f in enumerate(frames):
        sims = engine.scores("dinov2",decode_image(archive.read(f.member)),bank)
        for rep, state in enumerate(states):
            order = ("margin","gain") if (i+rep)%2 else ("gain","margin")
            for slot,p in enumerate(order,1):
                ctl = state[p,50]
                engine.synchronize()
                start = perf_counter_ns()
                first, score = engine.route_score(sims,bank,POLICY[p],ctl)
                call = ctl.step(score)
                elapsed = perf_counter_ns()-start
                rows.append(dict(experiment=exp,query_frame=f.number,repeat=rep+1,slot=slot,
                                 policy=p,score=score,first_frame=first,salad_called=int(call),gate_us=elapsed/1000))
    return rows


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_name()
    if "T4" not in gpu:
        raise RuntimeError("Requires T4")
    OUT.mkdir(parents=True,exist_ok=True)
    model = json.loads(MODEL.read_text())["gain"]
    prior = thresholds()
    rng = Random(42)
    engine = adaptive.OnlineRetrieval("cuda",None,first_stage="dinov2")
    rows, micro = [], []
    for dataset, split, pairs, bounds in (
        (nordland,"nordland_test",nordland.NL_EXPERIMENTS,nordland.ROUTE_SPLITS["test"]),
        (gardens_point,"gardens_point_external",gardens_point.GP_EXPERIMENTS,slice(None)),
    ):
        verify_archive(dataset.DEFAULT_ARCHIVE,dataset.ORIGINAL_ARCHIVE_MD5)
        with ZipFile(dataset.DEFAULT_ARCHIVE) as archive:
            for case in adaptive.experiment_cases(archive,dataset,split,pairs,bounds):
                banks = {name:engine.bank(archive,case,name) for name in engine.encoders}
                frames = sorted(case.queries,key=lambda f:f.number)
                n = len(frames)
                warm = controllers(adaptive.WARMUP,[50],model,prior)
                for f in frames[:adaptive.WARMUP]:
                    payload = archive.read(f.member)
                    for p in POLICY:
                        engine.infer(payload,banks,POLICY[p],controller=warm.get((p,50)))
                controls = controllers(n,BUDGETS,model,prior)
                tasks = list(controls)+[("salad",100)]
                print(case.experiment,"start",n,flush=True)
                for pos,f in enumerate(frames,1):
                    payload = archive.read(f.member)
                    rng.shuffle(tasks)
                    for slot,(p,b) in enumerate(tasks,1):
                        times = {}
                        first,second,score,elapsed = engine.infer(
                            payload,banks,POLICY[p],stage_times=times,controller=controls.get((p,b)))
                        pred = first if second is None else second
                        rows.append(dict(experiment=case.experiment,split=split,position=pos,query_frame=f.number,
                                         slot=slot,policy=p,budget_pct=b,score=score,first_frame=first,
                                         salad_frame=second,predicted_frame=pred,salad_called=int(second is not None),
                                         correct=int(abs(pred-f.number)<=2),latency_ms=elapsed,**times))
                    if pos%100==0 or pos==n:
                        print(case.experiment,pos,"/",n,flush=True)
                micro.extend(gate_only(engine,banks["dinov2"],frames,archive,model,prior,case.experiment))
                write_table(OUT/"per_query.csv",rows)
                write_table(OUT/"gate_samples.csv",micro)
                print(case.experiment,"gate pairs complete",flush=True)
    protocol = dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,seed=42,
                    models={name:enc.provenance for name,enc in engine.encoders.items()},
                    reference_builds=engine.reference_builds,tolerance=2,thresholds=prior,
                    model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                    threshold_sha256=hashlib.sha256((SRC/"thresholds.csv").read_bytes()).hexdigest(),
                    order="Chronological per sequence. Randomize all 19 configurations per frame, reset per stream.",
                    gate="Six paired repeats per frame at 50%, alternating order. From synchronized DINOv2 GPU scores "
                         "through feature extraction, host readback, prediction and quota update. Separate pass.",
                    timing="Batch one, decode through synchronized prediction. Excludes ZIP, bank build, initial load "
                           "and 8 warmup frames per policy. No queue. First stage includes score extraction. "
                           "Quota update is in routing_and_sync_ms. Do not add gate timings to request timings.")
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")


if __name__=="__main__":
    run()
