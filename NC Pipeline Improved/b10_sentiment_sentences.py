"""B10 (new switch): sentence sentiment from a pretrained local model, replacing B7's reader.

    ../NC\\ Pipeline/.venv/bin/python b10_sentiment_sentences.py [--gpus 0,1]

Every B2 sentence (raw text, rows aligned with out/b2_sentence_rows.npy) is scored by
cardiffnlp/twitter-roberta-base-sentiment-latest (runs locally): signal = P(positive) - P(negative), -1..+1.
On the human polarity labels it is right on 96% of dimension labels (B7's reader: 87%, stars: 68%), and 92% on
2-4 star reviews, where stars say nothing (b8_compare.py signals).
Output: out/b10_sentence_sentiment.npy (float16, one value per sentence).
"""
import argparse
import time

import numpy as np
import torch
import torch.multiprocessing as mp

from b9_nli_sentences import raw_sentences
from common_b import OUT

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"


def worker(gpu, idx, texts, out_path, batch):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = f"cuda:{gpu}"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, dtype=torch.float16).to(dev).eval()
    lab = {v.lower(): k for k, v in model.config.id2label.items()}
    pos, neg = lab["positive"], lab["negative"]
    res = np.zeros(len(idx), dtype=np.float16)
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, len(idx), batch):
            sl = [texts[i] for i in idx[s:s + batch]]
            enc = tok(sl, truncation=True, max_length=128, padding=True, return_tensors="pt").to(dev)
            p = model(**enc).logits.float().softmax(-1)
            res[s:s + len(sl)] = (p[:, pos] - p[:, neg]).cpu().numpy().astype(np.float16)
            if (s // batch) % 500 == 0:
                print(f"gpu{gpu}: {s + len(sl):,}/{len(idx):,}, {time.time() - t0:.0f}s", flush=True)
    np.save(out_path, res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args()
    rows, raw = raw_sentences()
    saved = np.load(OUT / "b2_sentence_rows.npy")
    assert len(rows) == len(saved) and (rows == saved).all(), "sentence split differs from B2"
    order = np.argsort([len(x) for x in raw])
    gpus = [int(g) for g in a.gpus.split(",")]
    parts = [order[k::len(gpus)] for k in range(len(gpus))]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(g, p, raw, OUT / f"b10_part{g}.npy", a.batch)) for g, p in zip(gpus, parts)]
    [p.start() for p in procs]
    [p.join() for p in procs]
    assert all(p.exitcode == 0 for p in procs)
    res = np.zeros(len(raw), dtype=np.float16)
    for g, p in zip(gpus, parts):
        res[p] = np.load(OUT / f"b10_part{g}.npy")
        (OUT / f"b10_part{g}.npy").unlink()
    np.save(OUT / "b10_sentence_sentiment.npy", res)
    print(f"{len(raw):,} sentences in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
