"""Explore standardization and distribution shifts without using correctness labels."""
from .exp28_features import OUT,GROUPS,select,json,np,pd


def main():
    features = np.load(OUT/"features.npz")
    fits = json.loads((OUT/"frozen.json").read_text())["models"]
    rows=[]
    for scene in features.files:
        if scene=="NL_train":
            continue
        target = "Oxford" if scene.startswith("Oxford") else "GP" if scene.startswith("GP") else (
                 "Corridor" if scene=="Corridor" else "NL")
        t=fits[target]
        src=(np.vstack([features[s] for s in t["sources"]])-t["center"])/t["scale"]
        test=(features[scene]-t["center"])/t["scale"]
        for name in GROUPS:
            use=select(name)
            rows.append(dict(scene=scene,group=name,
                mean_abs_shift=np.abs(test[:,use].mean(0)).mean(),
                max_abs_shift=np.abs(test[:,use].mean(0)).max(),
                source_clip_pct=100*(np.abs(src[:,use])>4).mean(),
                target_clip_pct=100*(np.abs(test[:,use])>4).mean()))
    data=pd.DataFrame(rows)
    data.to_csv(OUT/"shift.csv",index=False)
    print(data.groupby("group").mean(numeric_only=True))
    print(data.nlargest(5,"mean_abs_shift"))


if __name__=="__main__":
    main()
