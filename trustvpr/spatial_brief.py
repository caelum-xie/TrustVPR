"""Publish all nine validation-selected online operating points, including paired gaps."""
import csv
from .spatial import B, OUT, write_table


def load(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def main():
    rows = load("summary.csv")
    pairs = load("paired.csv")
    records = []
    for b in map(str,B):
        options = [r for r in rows if r["split"]=="validation" and r["scene"]=="Nordland"
                   and r["policy"]=="online" and r["budget"]==b]
        assert len(options)==6
        best = min(options,key=lambda r:(-float(r["r1"]),float(r["risk"])))
        for r in rows:
            if r["split"]!="eval" or any(r[k]!=best[k] for k in ("pool","layout","policy","budget")):
                continue
            delta = next(v for v in pairs if v["comparison"]=="salad" and
                         all(v[k]==r[k] for k in ("split","scene","pool","layout","policy","budget")))
            item = dict(validation_r1=best["r1"],**r)
            for k in ("r1","risk","severe","ms"):
                for suffix in ("","_lo","_hi"):
                    item["vs_salad_"+k+suffix] = delta[k+suffix]
            records.append(item)
    assert len(records)==72
    write_table(OUT/"selected.csv",records)
    lines = ["# EXP-12 分档结果","",
             "每档按合并 Nordland 验证段的 Recall@1 选择在线方案，同分时取平均风险较低者。"
             "单出口只检查第 10 层，双出口检查第 8、10 层。下表展示冻结方案在各域的表现。"
             "Δ 是相对同机完整 SALAD 的配对差，方括号为 95% 区间。",""]
    for scene in ("all","Nordland","Gardens Point"):
        lines.extend(["## "+scene,"",
                      "|预算 %|池化 / 出口|R@1 %|风险|严重 %|早退 %|绝对偏差 pp|均值 ms|Δ R@1 pp|Δ ms|",
                      "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for r in records:
            if r["scene"]!=scene:
                continue
            def gap(k):
                return "{:+.2f} [{:+.2f}, {:+.2f}]".format(*(float(r["vs_salad_"+k+s]) for s in ("","_lo","_hi")))
            cells = [r["budget"],r["pool"]+" / "+r["layout"]]
            cells += [format(float(r[k]),".3f" if k=="risk" else ".2f")
                      for k in ("r1","risk","severe","early_pct","abs_bias_pp","ms")]
            lines.append("|"+"|".join(cells+[gap("r1"),gap("ms")])+"|")
        lines.append("")
    (OUT/"selected.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    main()
