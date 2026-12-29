"""Verify the original frozen parameters after the image-source correction."""
from .exp20_model import OUT,json,e,DEPTHS,TARGETS,train,threadpool_limits
from .exp20_kitti import LOCK,digest


def main():
    assert digest(OUT/"frozen.json")==LOCK
    frozen=json.loads((OUT/"frozen.json").read_text())["models"]
    data=e.data()
    for k in DEPTHS:
        for target in TARGETS:
            key=f"{k}_{target}"
            assert train(k,target,data[322,k])==frozen[key],key
    print("Reproduced all 15 frozen parameter sets without KITTI features.")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
