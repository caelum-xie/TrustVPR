"""Single-pass SALAD. Route on the global token before computing local assignments."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import confidence, nordland, salad
from .cached_sequences import Sequence, load_sequences
from .gain_routing import Stream, fit
from .retrieval import cosine_scores

OUT = Path("results/shared_backbone")
DIM = salad.CONFIG["aggregation"]["token_dim"]


def train():
    OUT.mkdir(exist_ok=True, parents=True)
    encoder = salad.SequenceFeatures(salad.DEFAULT_CACHE, "cpu", 32)
    banks, _ = load_sequences(nordland, ("NL1",), nordland.NL_EXPERIMENTS, encoder)
    def streams(split):
        entries = []
        for ref, query in nordland.NL_EXPERIMENTS.values():
            a, b = [banks[k].select(nordland.ROUTE_SPLITS[split]) for k in (ref, query)]
            refs = np.array([f.number for f in a.frames])
            frames = np.array([f.number for f in b.frames])
            # Slice before retrieval. Cosine scoring renormalizes the scaled global prefix.
            x, short, _, _ = confidence.retrieval_features(
                Sequence(a.frames, a.vectors[:,:DIM]), Sequence(b.frames, b.vectors[:,:DIM]), 2)
            full = abs(refs[cosine_scores(b.vectors,a.vectors).argmax(axis=1)]-frames)<=2
            entries.append(Stream(frames,x,short.astype(int),full.astype(int),x[:,1]))
            print(split,ref,len(frames),short.mean(),full.mean())
        return entries
    fit(streams("train"),streams("validation"),output=OUT,policies=("gain",))


def finish(head, patches, projected):
    """SALAD v1.0.0 local branch with the already projected token. Preserve AMP reductions."""
    # Use the exact transport function from the hash-verified SALAD module.
    transport = head.forward.__globals__["log_optimal_transport"]
    local = head.cluster_features(patches).flatten(2)
    logits = head.score(patches).flatten(2)
    weights = transport(logits, head.dust_bin, 3).exp()[:,:-1,:]
    pooled = (local.unsqueeze(2)*weights.unsqueeze(1)).sum(dim=-1)
    blocks = F.normalize(pooled,p=2,dim=1).flatten(1)
    return F.normalize(torch.cat((projected,blocks),dim=-1),p=2,dim=-1)


def backbone(encoder, batch):
    features = encoder.model["backbone"].forward_features(batch)
    h,w = (axis//14 for axis in batch.shape[-2:])
    patches = features["x_norm_patchtokens"].transpose(1,2).reshape(len(batch),768,h,w)
    token = features["x_norm_clstoken"]
    projected = F.normalize(encoder.model["aggregator"].token_features(token),p=2,dim=-1)
    return patches,token,projected


if __name__ == "__main__":
    train()
