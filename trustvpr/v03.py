"""Dependency-free replay of the archived EXP-42 fixed8 policy."""
import csv
import hashlib
import json
import math
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/v0.3.json"
DATA = ROOT / "results/exp42/replay.csv"


def priority(margin, cuts):
    """Interpolate negative margin against reversed source deciles."""
    x = [-v for v in reversed(cuts)]
    i = bisect_right(x, -margin)
    if not i:
        return 0.
    if x[i-1] == -margin:
        return i / 10
    if i == len(x):
        return 1.
    return (i + (-margin - x[i-1]) / (x[i] - x[i-1])) / 10


def search(c, f, p):
    def rank(k, weight):
        scores = [math.log1p(f[i]) + weight*c[i] for i in range(k)]
        j = max(range(k), key=scores.__getitem__)
        if f[j] < p["min_inliers"] or f[j] < f[0] + p["min_gain"]:
            j = 0
        return j, scores

    for k in range(p["min_depth"], len(c)+1):
        if k == len(c):
            break
        j, scores = rank(k, p["search_weight"])
        lead = scores[j] - max(scores[:j] + scores[j+1:])
        if f[j] >= p["clear_inliers"] and lead >= math.log(p["lead_ratio"]):
            break
        estimate = min(p["cap"], max(p["floor"], p["factor"] * max(f[:k])))
        if scores[j] >= math.log1p(estimate) + p["search_weight"] * c[k]:
            break
    return k, rank(k, p["final_weight"])[0]


def decisions(rows, cuts, budget, policy):
    left = len(rows) * budget // 100
    price = 1 - budget/100
    for i, (cosines, support, risks) in enumerate(rows):
        score = priority(cosines[0]-cosines[1], cuts)
        call = left > 0 and (score >= price or left == len(rows)-i)
        k, j = search(cosines, support, policy) if call else (0, 0)
        left -= call
        price += policy["step"] * (int(call) - budget/100)
        yield k, j+1, risks[0], risks[j]


def load():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError("EXP-42 evidence checksum mismatch")
    scenes = defaultdict(list)
    with DATA.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            scenes[row["scene"]].append(tuple(
                list(map(kind, row[key].split())) for kind, key in
                [(float, "cosine"), (int, "inliers"), (int, "risk")]))
    return cfg, scenes


def evaluate(cfg, scenes, budget):
    stats = []
    for name, rows in scenes.items():
        cuts = cfg["cuts"][cfg["family"][name]]
        d = list(decisions(rows, cuts, budget, cfg["policy"]))
        stats.append((100*mean(r == 0 for _, _, _, r in d),
                      mean(r for _, _, _, r in d),
                      100*mean(k > 0 for k, *_ in d), mean(k for k, *_ in d),
                      sum(b > 0 and r == 0 for _, _, b, r in d),
                      sum(b == 0 and r > 0 for _, _, b, r in d)))
    return tuple((mean if i < 4 else sum)(x) for i, x in enumerate(zip(*stats)))


if __name__ == "__main__":
    config, records = load()
    print("budget    R@1%     risk    call%    pairs  fixed  harmed")
    for b in config["budgets"]:
        print(f"{b:5d}    %6.3f   %.4f  %7.3f   %.4f  %5d   %5d" %
              evaluate(config, records, b))
