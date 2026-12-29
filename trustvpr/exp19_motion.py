"""Train-only low-motion proxy for the station stop."""
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from .image_archive import decode_image

OUT = Path("results/exp19")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    deltas = []
    with ZipFile("data/exit18/train.zip") as z:
        for seq in json.loads(z.read("train.json")):
            a = np.stack([np.array(decode_image(z.read(f)).convert("L").resize((64,36)),float) for f in seq])
            a = a[:,6:30,5:-5]
            d = np.abs(a[5:]-a[:-5]).mean((1,2))
            deltas.append(pd.Series(np.pad(d,(2,3),mode="edge")).rolling(15,center=True,min_periods=1).median())
    df = pd.DataFrame(dict(summer=deltas[0],winter=deltas[1]))
    df["frame"] = np.arange(981,2001)
    df["stop"] = (df.summer<5)&(df.winter<5)
    df.to_csv(OUT/"motion.csv",index=False)
    print(df.groupby(df.index//60).mean().round(2))
    print(df[df.stop].groupby((~df.stop).cumsum()).frame.agg(["min","max","count"]).head(20))


if __name__=="__main__":
    main()
