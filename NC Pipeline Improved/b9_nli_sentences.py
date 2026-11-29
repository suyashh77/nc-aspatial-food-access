"""B9 (new switch): zero-shot NLI dimension scores for every B2 sentence, with a local DeBERTa model.

    ../NC\\ Pipeline/.venv/bin/python b9_nli_sentences.py [--gpus 0,1] [--limit N]

For each sentence (raw text, split exactly as b2_sentences.py; the cleaned text decides which sentences count, so the
rows line up with out/b2_sentence_rows.npy) and each dimension, the entailment probability of one hypothesis written
from the raters' codebook (b8_compare.NLI_HYP). Model: MoritzLaurer/deberta-v3-base-zeroshot-v2.0 (runs locally;
nothing leaves the machine). Output: out/b9_nli_sentence_scores.npy, float16 (n_sentences x 5), DIMS order.
Sentences are length-sorted for speed and the work is split across the GPUs given.
"""
import argparse
import re
import time

import numpy as np
import torch
import torch.multiprocessing as mp

from common_b import C, DIMS, OUT

MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"


def raw_sentences():
    import pandas as pd
    from step1_embed import clean_text
    SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|(?<=[.!?])(?=[A-Z])")
    rv = pd.read_parquet(C.DATA / "step1_reviews.parquet", columns=["text"])
    rows, raw = [], []
    for i, t in enumerate(rv.text.to_numpy()):
        for p in SPLIT.split(str(t)):
            if len(clean_text(p).strip().split()) >= 2:
                rows.append(i)
                raw.append(p.strip()[:600])
    return np.array(rows), raw


def worker(gpu, idx, texts, hyps, out_path, batch):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = f"cuda:{gpu}"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, torch_dtype=torch.float16).to(dev).eval()
    ent = [i for i, l in model.config.id2label.items() if l.lower().startswith("entail")][0]
    res = np.zeros((len(idx), len(hyps)), dtype=np.float16)
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, len(idx), batch):
            sl = [texts[i] for i in idx[s:s + batch]]
            for j, h in enumerate(hyps):
                enc = tok(sl, [h] * len(sl), truncation=True, max_length=160, padding=True, return_tensors="pt").to(dev)
                p = model(**enc).logits.float().softmax(-1)[:, ent]
                res[s:s + len(sl), j] = p.cpu().numpy().astype(np.float16)
            if (s // batch) % 200 == 0:
                print(f"gpu{gpu}: {s + len(sl):,}/{len(idx):,} sentences, {time.time() - t0:.0f}s", flush=True)
    np.save(out_path, res)


def main():
    from b8_compare import NLI_HYP
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    rows, raw = raw_sentences()
    saved = np.load(OUT / "b2_sentence_rows.npy")
    assert len(rows) == len(saved) and (rows == saved).all(), "sentence split differs from B2"
    n = a.limit or len(raw)
    order = np.argsort([len(x) for x in raw[:n]])
    gpus = [int(g) for g in a.gpus.split(",")]
    parts = [order[k::len(gpus)] for k in range(len(gpus))]
    hyps = [NLI_HYP[d] for d in DIMS]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(g, p, raw, hyps, OUT / f"b9_part{g}.npy", a.batch)) for g, p in zip(gpus, parts)]
    [p.start() for p in procs]
    [p.join() for p in procs]
    assert all(p.exitcode == 0 for p in procs)
    res = np.zeros((n, len(DIMS)), dtype=np.float16)
    for g, p in zip(gpus, parts):
        res[p] = np.load(OUT / f"b9_part{g}.npy")
        (OUT / f"b9_part{g}.npy").unlink()
    name = "b9_nli_sentence_scores.npy" if not a.limit else f"b9_nli_sentence_scores_first{n}.npy"
    np.save(OUT / name, res)
    print(f"{n:,} sentences x {len(DIMS)} hypotheses in {time.time() - t0:.0f}s -> {name}", flush=True)


if __name__ == "__main__":
    main()
