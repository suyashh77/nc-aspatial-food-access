"""D12. How much does Pipeline A's one change to Teresa's cleaning (14 NC chain names added to her stopword list) move
the labels? Pipeline A otherwise follows her stage 1 verbatim.

Re-cleans every review with her 41-word list only, re-embeds the reviews whose cleaned text differs, and sends them
through stage 4's assignment (nearest saved topic embedding; no refit), then compares topics, dimension labels and
store raw means with Pipeline A. Output: decisions/out/d12_stopwords.json
"""
import json

from common import *
import step4_match as S4
from step1_embed import clean_text

rv = pd.read_parquet(C.DATA / "step1_reviews.parquet", columns=["store_id", "rating", "text", "processed_text"])
teresa = rv.text.map(lambda t: clean_text(t, C.TERESA_STOPWORDS))
diff = (teresa != rv.processed_text).to_numpy()
R = {"reviews": int(len(rv)), "reviews_changed_by_nc_words": int(diff.sum()), "share": round(float(diff.mean()), 4)}
from sentence_transformers import SentenceTransformer
m = SentenceTransformer(C.EMBEDDING_MODEL, device="cuda")
E = m.encode(teresa[diff].tolist(), batch_size=1024, show_progress_bar=False).astype(np.float32)
te, tids = S4.load_topic_embeddings()
new_topic, _ = S4.transform_assign(E, te, tids)
a = pd.read_parquet(C.DATA / "step4_review_dims.parquet", columns=["topic", "pred_dim", "pred_dim2", "pred_dim3"])
old_topic = a.topic.to_numpy()[diff]
R["topic_changed"] = int((new_topic != old_topic).sum())
R["topic_changed_share_of_all_reviews"] = round(float((new_topic != old_topic).sum() / len(rv)), 5)
tab = pd.read_csv(C.DATA / "step4_topic_dims.csv").set_index("Topic")
valid = set(pd.read_csv(C.DATA / "step5_manual_scores.csv").query("manual_topic_status == 'valid'").Topic)
dims = lambda t: frozenset() if t not in valid or t not in tab.index else frozenset(x for x in tab.loc[t, ["pred_dim", "pred_dim2", "pred_dim3"]] if isinstance(x, str))
old_d = [dims(t) for t in old_topic]
new_d = [dims(t) for t in new_topic]
R["label_set_changed"] = int(sum(o != n for o, n in zip(old_d, new_d)))
R["label_set_changed_share_of_all_reviews"] = round(R["label_set_changed"] / len(rv), 5)
# store raw means (star signal) with and without the NC words, stores with >= 20 reviews on the dimension
sig = rv.rating.map(C.SIGNAL).to_numpy()
idx = np.flatnonzero(diff)
all_d = [dims(t) for t in a.topic.to_numpy()]
alt_d = list(all_d)
for k, i in enumerate(idx):
    alt_d[i] = new_d[k]
def means(dsets):
    rows = [(s, d, x) for s, ds, x in zip(rv.store_id.to_numpy(), dsets, sig) for d in ds if x == x]
    g = pd.DataFrame(rows, columns=["store_id", "dim", "sig"]).groupby(["store_id", "dim"]).sig.agg(["mean", "size"])
    return g[g["size"] >= 20]["mean"].unstack()
M0, M1 = means(all_d), means(alt_d)
R["store_raw_mean_spearman"] = {d: round(float(pd.concat([M0[d], M1[d]], axis=1).dropna().corr(method="spearman").iloc[0, 1]), 4) for d in DIMS}
R["store_raw_mean_max_abs_diff"] = {d: round(float((M0[d] - M1[d]).abs().max()), 4) for d in DIMS}
(OUT / "d12_stopwords.json").write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
