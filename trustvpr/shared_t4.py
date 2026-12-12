"""Interleave shared SALAD, separate ViT-S/14 cascade and standalone endpoints."""
import hashlib
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns
from zipfile import ZipFile

import torch
import torch.nn.functional as F

from . import adaptive, gardens_point, nordland
from .benchmark import write_table
from .gain_routing import PriorityBudget
from .image_archive import verify_archive, decode_image
from .online_budget import BUDGETS
from .shared_backbone import OUT as TRAINED, DIM, backbone, finish

OUT = Path("results/shared_t4")
MODELS = {"shared":TRAINED/"models.json", "separate":Path("results/gain_routing/models.json")}
CONFIGS = [(p,b) for p in MODELS for b in BUDGETS]+[("token",0),("salad",100)]


class SharedRetrieval:
    """Standalone shared path needs only a loaded SALAD encoder and the full gallery."""
    def __init__(self, encoder, bank):
        self.encoder = encoder
        self.bank = bank
        self.global_bank = F.normalize(bank.descriptors[:,:DIM].contiguous(), dim=1)
        self.head = encoder.model["aggregator"]

    def prepare(self, payload):
        return self.encoder.transform(decode_image(payload)).unsqueeze(0).to(self.encoder.device)

    def begin(self, batch):
        with torch.autocast("cuda",dtype=torch.float16):
            return backbone(self.encoder,batch)

    @torch.inference_mode()
    def infer(self,payload,controller=None,*,margin=False,recompute=False):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        batch = self.prepare(payload)
        patches,_,projected = self.begin(batch)
        sims = torch.mv(self.global_bank,F.normalize(projected.float(),dim=1)[0])
        if controller is None:
            first = int(self.bank.frames[sims.argmax().item()])
            score,call = None,False
        elif margin:
            top,idx = sims.topk(2)
            first = int(self.bank.frames[idx[0].item()])
            score = float(top[0].item()-top[1].item())
            call = controller.step(score)
        else:
            x,ids = adaptive.confidence.describe_scores(sims.cpu().numpy()[None,:],self.bank.frames,2)
            first = int(ids[0,0])
            score = controller.score(x[0])
            call = controller.step(score)
        split = perf_counter_ns()
        second = None
        if call:
            if recompute:
                # Hold the input, projection and decision fixed. Repeat only the ViT.
                with torch.autocast("cuda",dtype=torch.float16):
                    features = self.encoder.model["backbone"].forward_features(batch)
                    patches = features["x_norm_patchtokens"].transpose(1,2).reshape_as(patches)
            with torch.autocast("cuda",dtype=torch.float16):
                full = finish(self.head,patches,projected)
            result = torch.mv(self.bank.descriptors,F.normalize(full.float(),dim=1)[0])
            second = int(self.bank.frames[result.argmax().item()])
        torch.cuda.synchronize()
        end = perf_counter_ns()
        return first,second,score,(end-start)/1e6,(end-split)/1e6 if call else 0.

    def check(self,payload):
        patches,token,projected = self.begin(self.prepare(payload))
        with torch.autocast("cuda",dtype=torch.float16):
            expected = self.head((patches,token))
            actual = finish(self.head,patches,projected)
        torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-5)
        return float((actual-expected).abs().max().item())


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_name()
    if "T4" not in gpu:
        raise RuntimeError("Requires T4")
    OUT.mkdir(parents=True,exist_ok=True)
    models = {p:json.loads(path.read_text())["gain"] for p,path in MODELS.items()}
    rng = Random(42)
    engine = adaptive.OnlineRetrieval("cuda",None,first_stage="dinov2")
    rows,checks = [],[]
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
                def run_one(payload,p,ctl):
                    if p in ("shared","token"):
                        return shared.infer(payload,ctl)
                    times = {}
                    policy = "always_salad" if p=="salad" else "learned_priority"
                    result = engine.infer(payload,banks,policy,stage_times=times,controller=ctl)
                    return (*result,times["salad_ms"])
                warm = {p:PriorityBudget(models[p],adaptive.WARMUP,50) for p in models}
                for f in frames[:adaptive.WARMUP]:
                    payload = archive.read(f.member)
                    checks.append(shared.check(payload))
                    for p in ("shared","separate","token","salad"):
                        run_one(payload,p,warm.get(p))
                controls = {(p,b):PriorityBudget(models[p],n,b) for p,b in CONFIGS if p in models}
                tasks = CONFIGS.copy()
                print(case.experiment,"start",n,"max error",max(checks),flush=True)
                for pos,f in enumerate(frames,1):
                    payload = archive.read(f.member)
                    rng.shuffle(tasks)
                    for slot,(p,b) in enumerate(tasks,1):
                        first,second,score,elapsed,tail = run_one(payload,p,controls.get((p,b)))
                        pred = first if second is None else second
                        rows.append(dict(experiment=case.experiment,split=split,position=pos,query_frame=f.number,
                                         slot=slot,policy=p,budget_pct=b,score=score,first_frame=first,
                                         full_frame=second,predicted_frame=pred,full_called=int(second is not None),
                                         correct=int(abs(pred-f.number)<=2),latency_ms=elapsed,full_branch_ms=tail))
                    if pos%100==0 or pos==n:
                        print(case.experiment,pos,"/",n,flush=True)
                write_table(OUT/"per_query.csv",rows)
    protocol = dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,seed=42,
                    models={name:enc.provenance for name,enc in engine.encoders.items()},
                    reference_builds=engine.reference_builds,tolerance=2,global_dim=DIM,
                    model_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in MODELS.items()},
                    checked_frames=len(checks),max_full_descriptor_error=max(checks),
                    order="Chronological, shuffle 20 policies per query, independent quotas reset per sequence.",
                    timing="Decode to synchronized retrieval incl. shared or separate fallback. No queue, ZIP read, "
                           "gallery build, weight loading or warmup. Batch one, 8 warmups per policy family.",
                    budget="Rate of full SALAD descriptors. Shared and token always use ViT-B. "
                           "Shared reuses the patches and projected token. Separate starts with ViT-S.")
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")


if __name__=="__main__":
    run()
