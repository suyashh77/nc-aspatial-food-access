"""Rebuild out/b2_sentence_embeddings.npy (not in the Drive package) without refitting anything.

    ../NC\\ Pipeline/.venv/bin/python b2_embed_sentences.py      # ~5 min on a GPU

Splits the reviews exactly as b2_sentences.py does, embeds the sentences with the same MiniLM model, and checks the
result against the saved B2 outputs: the sentence -> review rows must equal out/b2_sentence_rows.npy, and the topic
centroids recomputed from the new embeddings and the saved sentence topics must match out/b2_centroids.npz.
Stops without writing if either check fails. Never touches the topics.
"""
import re
import time

from common_b import *
from step1_embed import clean_text

t0 = time.time()
rv = pd.read_parquet(C.DATA / "step1_reviews.parquet", columns=["text"])
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|(?<=[.!?])(?=[A-Z])")        # same as b2_sentences.py
rows, sents = [], []
for i, t in enumerate(rv.text.to_numpy()):
    for p in SPLIT.split(str(t)):
        c = clean_text(p).strip()
        if len(c.split()) >= 2:
            rows.append(i)
            sents.append(c)
rows = np.array(rows)
saved_rows = np.load(OUT / "b2_sentence_rows.npy")
assert len(rows) == len(saved_rows) and (rows == saved_rows).all(), "sentence split differs from the saved B2 run"
from sentence_transformers import SentenceTransformer
m = SentenceTransformer(C.EMBEDDING_MODEL, device="cuda")
E = m.encode(sents, batch_size=2048, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
z = np.load(OUT / "b2_centroids.npz")
cid, cen = centroids(E, np.load(OUT / "b2_sentence_topics.npy"))
order = [list(cid).index(t) for t in z["ids"]]
diff = float(np.abs(cen[order] - z["cen"]).max())
print(f"{len(E):,} sentences; max centroid difference vs saved: {diff:.2e}; {time.time() - t0:.0f} s", flush=True)
assert diff < 1e-3, "centroids differ from the saved B2 run"
np.save(OUT / "b2_sentence_embeddings.npy", E)
