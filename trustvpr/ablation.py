"""T4 factorial experiment plus an identical-decision ViT recomputation control."""
import hashlib
import json
from itertools import product
from pathlib import Path
from random import Random
from zipfile import ZipFile

import numpy as np
import torch

from . import adaptive, gardens_point, nordland, salad
from .benchmark import write_table
from .cached_sequences import load_sequences
from .gain_routing import PriorityBudget, predict
from .image_archive import verify_archive
from .online_budget import BUDGETS, MarginBudget, thresholds
from .shared_t4 import SharedRetrieval, MODELS, DIM
from .retrieval import cosine_scores

OUT = Path("results/ablation")
CAL = OUT/"calibration.json"
LEVELS = (20,50,80)
FACTORS = tuple(product(("separate","shared"),("margin","gain"),("fixed","online")))
METHODS = (*FACTORS, ("recompute","gain","online"))
CONFIGS = [(*m,b) for b in LEVELS for m in METHODS]+[("salad","none","none",100)]


def calibrate():
    OUT.mkdir(parents=True,exist_ok=True)
    enc = salad.SequenceFeatures(salad.DEFAULT_CACHE,"cpu",32)
    banks,_ = load_sequences(nordland,("NL1",),nordland.NL_EXPERIMENTS,enc)
    margins = []
    for ref,query in nordland.NL_EXPERIMENTS.values():
        a,b = [banks[k].select(nordland.ROUTE_SPLITS["validation"]) for k in (ref,query)]
        sim = cosine_scores(b.vectors[:,:DIM],a.vectors[:,:DIM])
        top = np.sort(sim,axis=1).astype(float)
        margins.extend(top[:,-1]-top[:,-2])
    shared = {b:adaptive.threshold_at_rate(np.array(margins),b/100) for b in BUDGETS}
    cal = {"shared":shared,"separate":thresholds()}
    CAL.write_text(json.dumps(cal,indent=2),encoding="utf-8")


class Fixed:
    def __init__(self,cut,model):
        self.cut,self.model = cut,model

    def score(self,features):
        return float(predict(self.model,features))

    def step(self,x):
        return (-x if self.model is not None else x)<self.cut


def control(cfg,n,models,cal):
    arch,gate,rule,b = cfg
    if arch=="salad":
        return None
    base = "shared" if arch=="recompute" else arch
    model = models[base] if gate=="gain" else None
    prior = {int(k):v for k,v in (model["prior"] if model else cal[base]).items()}
    if rule=="fixed":
        return Fixed(prior[b],model)
    return PriorityBudget(model,n,b) if model else MarginBudget(n,b,prior)


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_name()
    if "T4" not in gpu:
        raise RuntimeError("Requires T4")
    models = {k:json.loads(v.read_text())["gain"] for k,v in MODELS.items()}
    cal = json.loads(CAL.read_text())
    engine = adaptive.OnlineRetrieval("cuda",None,first_stage="dinov2")
    rng = Random(42)
    rows = []
    for dataset, split, pairs, bounds in (
        (nordland,"nordland_test",nordland.NL_EXPERIMENTS,nordland.ROUTE_SPLITS["test"]),
        (gardens_point,"gardens_point_external",gardens_point.GP_EXPERIMENTS,slice(None)),
    ):
        verify_archive(dataset.DEFAULT_ARCHIVE,dataset.ORIGINAL_ARCHIVE_MD5)
        with ZipFile(dataset.DEFAULT_ARCHIVE) as archive:
            for case in adaptive.experiment_cases(archive,dataset,split,pairs,bounds):
                banks = {name:engine.bank(archive,case,name) for name in engine.encoders}
                shared = SharedRetrieval(engine.encoders["salad"],banks["salad"])
                frames = sorted(case.queries,key=lambda f:f.number)
                n = len(frames)
                def infer(payload,cfg,ctl):
                    arch,gate,rule,b = cfg
                    if arch in ("shared","recompute"):
                        return shared.infer(payload,ctl,margin=gate=="margin",recompute=arch=="recompute")
                    policy = {"gain":"learned_priority","margin":"top1_top2_margin","none":"always_salad"}[gate]
                    times = {}
                    output = engine.infer(payload,banks,policy,stage_times=times,controller=ctl)
                    return (*output,times["salad_ms"])
                warm = {c:control(c,adaptive.WARMUP,models,cal) for c in CONFIGS if c[-1] in (50,100)}
                for f in frames[:adaptive.WARMUP]:
                    payload = archive.read(f.member)
                    for c,ctl in warm.items():
                        infer(payload,c,ctl)
                controls = {c:control(c,n,models,cal) for c in CONFIGS}
                tasks = CONFIGS.copy()
                print(case.experiment,"start",n,flush=True)
                for pos,f in enumerate(frames,1):
                    payload = archive.read(f.member)
                    rng.shuffle(tasks)
                    for slot,c in enumerate(tasks,1):
                        arch,gate,rule,b = c
                        first,second,score,elapsed,tail = infer(payload,c,controls[c])
                        pred = first if second is None else second
                        rows.append(dict(experiment=case.experiment,position=pos,query_frame=f.number,slot=slot,
                                         architecture=arch,gate=gate,control=rule,budget_pct=b,score=score,
                                         first_frame=first,full_frame=second,predicted_frame=pred,
                                         full_called=int(second is not None),correct=int(abs(pred-f.number)<=2),
                                         latency_ms=elapsed,full_branch_ms=tail))
                    if pos%100==0 or pos==n:
                        print(case.experiment,pos,"/",n,flush=True)
                write_table(OUT/"per_query.csv",rows)
    protocol = dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,seed=42,
                    models={name:enc.provenance for name,enc in engine.encoders.items()},
                    reference_builds=engine.reference_builds,tolerance=2,levels=LEVELS,
                    sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in {**MODELS,"margin":CAL}.items()},
                    order="Chronological, shuffle 28 configurations per frame, reset per sequence.",
                    timing="Batch 1, decode to synchronized result. Excludes ZIP, gallery, loading and 8 warmups "
                           "per variant. Direct SALAD measured once per frame.",
                    calibration="Frozen NL validation deciles. Fixed uses margin < cut or -gain < cut. "
                                "Online uses same prior, 64 past scores and remaining quota.",
                    recompute="Same ViT-B token and decisions as shared gain online, rerun ViT-B on the same "
                              "input tensor only on fallback to isolate patch reuse.")
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")


if __name__=="__main__":
    run()
