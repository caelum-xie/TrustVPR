"""Maintainer export from full local EXP-40/42 logs. Run at repository root."""
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from .v03 import CONFIG, DATA, decisions, load


def main():
    models = json.loads(Path("results/exp42/models.json").read_text())
    q = pd.read_csv("results/exp42/queries.csv").query("method == 'fixed8'")
    family = q.set_index("scene").fold.to_dict()
    p = pd.read_csv("results/exp40/pairs.csv").sort_values(["scene", "i", "rank"])
    assert len(p) == len(q) == 25560 and len(family) == 10
    with DATA.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["scene", "i", "cosine", "inliers", "risk"])
        for (s, i), g in p.groupby(["scene", "i"]):
            assert list(g["rank"]) == list(range(1, 11))
            writer.writerow([s, i, *(" ".join(map(str, g[k].tolist()))
                                    for k in ["cosine", "F", "risk"])])
    cfg = json.loads(CONFIG.read_text())
    cfg.update(family=family, cuts={k: v["cuts"] for k, v in models.items()},
               sha256=hashlib.sha256(DATA.read_bytes()).hexdigest())
    CONFIG.write_text(json.dumps(cfg, indent=2)+"\n", encoding="utf8", newline="\n")
    cfg, scenes = load()
    for (s, b), g in q.groupby(["scene", "budget"]):
        assert s not in models[family[s]]["scenes"]
        actual = list(decisions(scenes[s], cfg["cuts"][family[s]], b, cfg["policy"]))
        expected = g.sort_values("i")[["pairs", "chosen_rank", "base_risk", "risk"]]
        assert actual == list(expected.itertuples(index=False, name=None)), (s, b)
    print(f"Verified {len(q)} archived fixed8 decisions.")


if __name__ == "__main__":
    main()
