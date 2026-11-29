"""B8 ablation: run the real Pipeline B (b_pipeline.py, then B6 16-minute markets and the Raleigh case study) for each
combination of the new switches, keep each run's outputs under out/b8/runs/<name>/, and score them.

    ../NC\\ Pipeline/.venv/bin/python b8_ablation.py [run] [score]

The last configuration is the new default (b_config.py) and runs with the star-signal diagnostic, so out/ is left
holding the final Pipeline B.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
RUNS = OUT / "b8" / "runs"
PY = str(HERE.parent / "NC Pipeline" / ".venv" / "bin" / "python")
CONFIGS = [  # name, labels, sentiment, recency half-life
    ("B_v1", "topics", "b7", "0"),
    ("v1_recency", "topics", "b7", "3"),
    ("v1_roberta", "topics", "roberta", "0"),
    ("nli_b7", "nli", "b7", "0"),
    ("nli_roberta", "nli", "roberta", "0"),
    ("B_v2", "nli", "roberta", "3"),
]
KEEP = ["b_store_scores.csv", "b_pipeline.json", "b_review_dims.parquet", "b6_tracts_b_equal.csv",
        "b6_local_market_b_equal.json", "b_raleigh_equal.json", "b_raleigh_stores_equal.csv"]
DIMS = ["Availability", "Accessibility", "Accommodation", "Affordability", "Acceptability"]


def run():
    for i, (name, lab, sen, hl) in enumerate(CONFIGS):
        env = dict(os.environ, B_LABELS=lab, B_SENTIMENT=sen, B_RECENCY_HALF_LIFE=hl, B_NLI_GATE="0")
        if i < len(CONFIGS) - 1:
            env["B_SKIP_STARS"] = "1"
        d = RUNS / name
        d.mkdir(parents=True, exist_ok=True)
        for cmd in (["b_pipeline.py"], ["b6_local_market.py", "--scores", "b", "--weights", "equal"], ["b_raleigh.py", "--weights", "equal"]):
            with open(d / f"{cmd[0]}.log", "w") as log:
                r = subprocess.run([PY, *cmd], cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
            if r.returncode:
                sys.exit(f"{name}: {cmd[0]} failed, see {d}/{cmd[0]}.log")
        for f in KEEP:
            shutil.copy2(OUT / f, d / f)
        print(name, "done", flush=True)


def score():
    sys.path.insert(0, str(HERE))
    from b8_harness import score as hscore
    a6 = pd.read_csv(HERE.parent / "NC Pipeline/data/step6_store_scores.csv").set_index("store_id")
    v1 = pd.read_csv(RUNS / "B_v1/b_store_scores.csv").set_index("store_id")
    res = {}
    for name, *_ in CONFIGS:
        d = RUNS / name
        bs = pd.read_csv(d / "b_store_scores.csv").set_index("store_id")
        bj = json.loads((d / "b_pipeline.json").read_text())
        b6 = pd.DataFrame(json.loads((d / "b6_local_market_b_equal.json").read_text())["regressions"]).set_index("outcome")
        ra = json.loads((d / "b_raleigh_equal.json").read_text())
        rd = pd.read_parquet(d / "b_review_dims.parquet").rename(columns={"text": "sig"})
        h = hscore(rd, f"RUN_{name}", note=f"Pipeline B run {name}")
        r = {"switches": bj.get("switches"), "reviews_with_a_dim": bj["reviews_with_a_dim"],
             "gold_f1": h["gold"]["micro"]["f1"], "gold_f1_random": h["gold"]["random_only"]["micro"]["f1"],
             "polarity": h["polarity"]["correct_given_label"], "distinct_raw": h["distinct"],
             "reliability_raw": {k: (v or {}).get("split_half") for k, v in h["reliability"].items()}}
        for dd in DIMS:
            j = pd.concat([bs[f"{dd}_b_mean"], a6[f"{dd}_pooled_mean_signal"], v1[f"{dd}_b_mean"]], axis=1, keys=["b", "a", "v1"])
            r.setdefault("rho_vs_A", {})[dd] = round(float(j[["b", "a"]].dropna().corr(method="spearman").iloc[0, 1]), 3)
            r.setdefault("rho_vs_B_v1", {})[dd] = round(float(j[["b", "v1"]].dropna().corr(method="spearman").iloc[0, 1]), 3)
            r.setdefault("tract16_b_black", {})[dd] = [round(float(b6.loc[f"E_{dd}_16", "b_pct_black_c"]), 3), round(float(b6.loc[f"E_{dd}_16", "p_pct_black_c"]), 4)]
            r.setdefault("wake8_B_b_black", {})[dd] = [ra["tracts_8min"][dd]["B"]["b_black"], ra["tracts_8min"][dd]["B"]["p"]]
            r.setdefault("rho_teresa_42", {})[dd] = ra["store_agreement_with_teresa"][dd]["B"]
        Bm = bs[[f"{dd}_b_mean" for dd in DIMS]]
        c = Bm.corr().to_numpy()
        r["distinct_pooled"] = round(float(c[np.triu_indices(5, 1)].mean()), 3)
        r["max_rhat_theta"] = max(v.get("rhat_max_theta", 0) for k, v in bj["diagnostics"].items() if k.startswith("text_"))
        res[name] = r
        print(name, {k: r[k] for k in ("gold_f1_random", "polarity", "distinct_pooled")}, r["tract16_b_black"], flush=True)
    (OUT / "b8" / "ablation.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    for step in sys.argv[1:] or ["run", "score"]:
        {"run": run, "score": score}[step]()
