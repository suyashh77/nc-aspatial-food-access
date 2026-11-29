"""B8: score Pipeline A, every B switch and the new ideas on one yardstick (b8_harness.py). Results: out/b8/*.json,
summary out/b8_compare.json. Sections are cached under out/b8/ and can be run one at a time:

    ../NC\\ Pipeline/.venv/bin/python b8_compare.py baseline labels signals ...
"""
import sys

from b8_harness import *
from common_b import unit

SECTIONS = {}


def section(f):
    SECTIONS[f.__name__] = f
    return f


@section
def baseline():
    score(a_rd(), "A", note="Pipeline A: whole-review topics, Teresa's first-person definitions, human topic check, star signal")
    score(a_rd("provisional"), "A_provisional_validity", note="A with the provisional (draft) topic list")
    fz = pd.read_parquet(C.DATA / "step4_review_dims_frozen.parquet", columns=["topic", "pred_dim", "pred_dim2", "pred_dim3"])
    inv = set(pd.read_csv(C.DATA / "step4_frozen_invalid_topics.csv").Topic)
    ok = ~fz.topic.isin(inv) & (fz.topic >= 0)
    parts = [pd.DataFrame({"row": np.flatnonzero(ok & fz[c].isin(DIMS)), "dim": fz[c][ok & fz[c].isin(DIMS)].to_numpy()}) for c in ("pred_dim", "pred_dim2", "pred_dim3")]
    p = pd.concat(parts).drop_duplicates()
    score(with_stars(p.row.to_numpy(), p.dim.to_numpy()), "A_frozen", note="Teresa's saved Raleigh model on NC reviews, her validity")
    b = pd.read_parquet(HERE / "out/b_review_dims.parquet")
    score(b.rename(columns={"text": "sig"}), "B_current", note="Pipeline B as run: B2 sentences + B4 definitions + human sentence check + B7 text signal")
    score(with_stars(b.row.to_numpy(), b.dim.to_numpy()), "B_current_stars", note="B's labels with the star signal (isolates labels from B7)")


# ------------------------------------------------------------------ shared pieces for the label variants
_cache = {}


def st_model(name=None):
    name = name or C.EMBEDDING_MODEL
    if name not in _cache:
        from sentence_transformers import SentenceTransformer
        _cache[name] = SentenceTransformer(name, device="cuda")
    return _cache[name]


def defs(kind):
    """(D, tau, delta): 'fp' = Teresa's first-person text (A), 'b4' = B4 codebook text, sentence by sentence (B)."""
    from definitions import embed_definitions
    if kind == "fp":
        return embed_definitions(st_model(), C.DEFINITIONS).astype(np.float64), C.SOFTMAX_TAU, C.MARGIN_DELTA
    z = np.load(HERE / "out/b4_definition_vectors.npz")
    return z["D"].astype(np.float64), float(z["tau"]), float(z["delta"])


def a_topics():
    if "a_topics" not in _cache:
        import step4_match as S4
        emb = np.load(C.DATA / "step1_embeddings.npy", mmap_mode="r")
        topic = pd.read_parquet(C.DATA / "step4_review_dims.parquet", columns=["topic"]).topic.to_numpy()
        ids, cen, _ = S4.centroids(emb, topic)
        _cache["a_topics"] = (topic, ids, np.asarray(cen, dtype=np.float64))
    return _cache["a_topics"]


def sentences():
    if "sent" not in _cache:
        _cache["sent"] = (np.load(HERE / "out/b2_sentence_rows.npy"), np.load(HERE / "out/b2_sentence_topics.npy"),
                          np.load(HERE / "out/b2_sentence_embeddings.npy", mmap_mode="r"))
    return _cache["sent"]


def valid_a():
    m = pd.read_csv(C.DATA / "step5_manual_scores.csv")
    return set(m.Topic[m.manual_topic_status == "valid"])


def valid_b2():
    m = pd.read_csv(HERE / "out/b2_manual_scores.csv")
    return set(m.Topic[m.manual_topic_status == "valid"])


def topic_route(unit_topic, unit_row, ids, cen, D, tau, delta, valid):
    """Teresa's matching: topic centroid vs definitions, softmax tau, extra labels within delta; units inherit their
    topic's dimensions; a review takes the union over its units."""
    import step4_match as S4
    tab = S4.sims_to_probs(pd.DataFrame(cen @ D.T, index=ids, columns=DIMS), tau, delta)
    rows, dims = [], []
    for c in ("pred_dim", "pred_dim2", "pred_dim3"):
        m = {t: d for t, d in tab[c].items() if isinstance(d, str) and t in valid}
        lab = pd.Series(unit_topic).map(m)
        ok = lab.notna().to_numpy()
        rows.append(unit_row[ok]); dims.append(lab.to_numpy()[ok])
    rd = pd.DataFrame({"row": np.concatenate(rows), "dim": np.concatenate(dims)}).drop_duplicates()
    return with_stars(rd.row.to_numpy(), rd.dim.to_numpy())


def review_max(unit_scores, unit_row, n_rows):
    """Per review and dimension, the max unit score (units = sentences); -inf where a review has no units."""
    out = np.full((n_rows, len(DIMS)), -np.inf, dtype=np.float32)
    for j in range(len(DIMS)):
        np.maximum.at(out[:, j], unit_row, unit_scores[:, j].astype(np.float32))
    return out


def fit_thresholds(S, gold_sets):
    """F1-optimal threshold per dimension on reviews with scores S (n x 5)."""
    t = np.zeros(len(DIMS))
    for j, d in enumerate(DIMS):
        y = np.array([d in g for g in gold_sets])
        cand = np.unique(np.quantile(S[:, j][np.isfinite(S[:, j])], np.linspace(0.02, 0.98, 97)))
        best = (-1, 0)
        for c in cand:
            p = S[:, j] >= c
            tp = (p & y).sum(); f = 2 * tp / (p.sum() + y.sum()) if p.sum() + y.sum() else 0
            best = max(best, (f, c))
        t[j] = best[1]
    return t


def threshold_variant(name, S_all, note, folds=5):
    """S_all: (n_reviews x 5) scores. Cross-validated gold predictions; thresholds refit on all gold for the full run."""
    g = gold_table()
    gs = list(g.dims)
    Sg = S_all[g.row.to_numpy()]
    rng = np.random.default_rng(RNG_SEED)
    fold = rng.permutation(len(g)) % folds
    pred = [set() for _ in range(len(g))]
    for k in range(folds):
        tr, te = fold != k, fold == k
        t = fit_thresholds(Sg[tr], [gs[i] for i in np.flatnonzero(tr)])
        for i in np.flatnonzero(te):
            pred[i] = {d for j, d in enumerate(DIMS) if Sg[i, j] >= t[j]}
    t = fit_thresholds(Sg, gs)
    r, c = np.nonzero(S_all >= t)
    rd = with_stars(r, np.array(DIMS, dtype=object)[c])
    R = score(rd, name, gold_pred=pred, note=note + f" Thresholds (all gold): {dict(zip(DIMS, np.round(t, 3)))}")
    R["thresholds"] = dict(zip(DIMS, [float(x) for x in t]))
    return rd, R


@section
def labels():
    nrev = len(reviews())
    topic, ids, cen = a_topics()
    rows_all = np.arange(nrev)
    srow, stop, SE = sentences()
    z = np.load(HERE / "out/b2_centroids.npz")
    bid, bcen = z["ids"], z["cen"].astype(np.float64)
    Dfp, tfp, dfp = defs("fp")
    Db4, tb4, db4 = defs("b4")
    # switches one at a time
    score(topic_route(topic, rows_all, ids, cen, Dfp, tfp, dfp, valid_a()), "L_A_rebuilt",
          note="A rebuilt from centroids (check: must equal A)")
    score(topic_route(topic, rows_all, ids, cen, Db4, tb4, db4, valid_a()), "L_B4_only",
          note="A's whole-review topics with B4's codebook definitions (B4 alone)")
    score(topic_route(stop, srow, bid, bcen, Dfp, tfp, dfp, valid_b2()), "L_B2_only",
          note="sentence topics with Teresa's first-person definitions (B2 alone)")
    score(topic_route(stop, srow, bid, bcen, Db4, tb4, db4, valid_b2()), "L_B2_B4",
          note="sentence topics + B4 definitions (B's labels)")
    # new: per-dimension thresholds instead of softmax tau/delta, on sentence topics (human sentence check kept)
    tsim = bcen @ Db4.T
    vb = valid_b2()
    pos = {t: i for i, t in enumerate(bid)}
    U = np.full((len(stop), len(DIMS)), -np.inf, dtype=np.float32)
    ok = np.array([t in vb and t in pos for t in stop])
    U[ok] = tsim[[pos[t] for t in stop[ok]]]
    threshold_variant("N1_topic_thresholds", review_max(U, srow, nrev),
                      "Sentence topics, B4 definitions, one cosine threshold per dimension tuned on the human gold (5-fold CV) instead of the softmax rule.")
    # new: topic-free, each sentence against the B4 definitions; with and without the human sentence-topic gate
    ssim = np.empty((len(srow), len(DIMS)), dtype=np.float32)
    for s in range(0, len(srow), 200_000):
        ssim[s:s + 200_000] = np.asarray(SE[s:s + 200_000], dtype=np.float32) @ Db4.T.astype(np.float32)
    _cache["ssim_b4"] = ssim
    threshold_variant("N2_sentence_direct", review_max(ssim, srow, nrev),
                      "No topics: each sentence's own embedding against the B4 definitions, one threshold per dimension (5-fold CV).")
    gated = np.where(ok[:, None], ssim, -np.inf).astype(np.float32)
    threshold_variant("N2b_sentence_direct_gated", review_max(gated, srow, nrev),
                      "As N2, but sentences in humanly invalid sentence topics give nothing.")


# ------------------------------------------------------------------ local models, scored on the gold reviews first
NLI_HYP = {  # one hypothesis per dimension, from the raters' codebook
    "Availability": "The reviewer talks about what the store has in stock: selection, variety, or items being out of stock.",
    "Accessibility": "The reviewer talks about getting to the store: location, distance, parking, traffic, or transit.",
    "Accommodation": "The reviewer talks about how the store fits their needs: hours, checkout lines, self checkout, layout, pickup, delivery, or payment such as EBT.",
    "Affordability": "The reviewer talks about prices, value, deals, coupons, or being overcharged.",
    "Acceptability": "The reviewer talks about quality, freshness, cleanliness, or how the staff treat customers.",
}


def gold_sentences():
    """Raw and cleaned sentences of the gold reviews, split exactly as B2 (cleaned text decides which sentences count)."""
    import re
    from step1_embed import clean_text
    SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|(?<=[.!?])(?=[A-Z])")
    g = gold_table()
    rv = pd.read_parquet(C.DATA / "step1_reviews.parquet", columns=["text"])
    out = []
    for gi, r in enumerate(g.row.to_numpy()):
        for piece in SPLIT.split(str(rv.text.iat[r])):
            c = clean_text(piece).strip()
            if len(c.split()) >= 2:
                out.append((gi, piece.strip(), c))
    return pd.DataFrame(out, columns=["gi", "raw", "clean"])


def gold_cv(name, unit_scores, unit_gi, note, folds=5):
    """Gold-only variant: review score = max over its sentences; thresholds by 5-fold CV. No store metrics."""
    g = gold_table()
    gs = list(g.dims)
    S = np.full((len(g), len(DIMS)), -np.inf)
    for j in range(len(DIMS)):
        np.maximum.at(S[:, j], unit_gi, unit_scores[:, j])
    rng = np.random.default_rng(RNG_SEED)
    fold = rng.permutation(len(g)) % folds
    pred = [set() for _ in range(len(g))]
    for k in range(folds):
        tr = fold != k
        t = fit_thresholds(S[tr], [gs[i] for i in np.flatnonzero(tr)])
        for i in np.flatnonzero(~tr):
            pred[i] = {d for j, d in enumerate(DIMS) if S[i, j] >= t[j]}
    R = {"name": name, "note": note, "gold": gold_scores(pred), "gold_only": True, "gold_pred": [sorted(x) for x in pred]}
    (B8 / f"{name}.json").write_text(json.dumps(R, indent=1, default=float))
    m = R["gold"]["micro"]
    ro = R["gold"]["random_only"]
    print(f"{name:34s} F1 {m['f1']:.3f} {m['f1_ci95']}  vs A {m['diff_vs_A']:+.3f} (p_better {m['p_better_than_A']})  "
          f"random-only F1 {ro['micro']['f1']:.3f} vs A {ro['diff_vs_A']:+.3f}  [gold only]", flush=True)
    return S, R


@section
def localmodels():
    from b4_definitions import B4_TEXT
    from definitions import sentences as def_sentences
    gsent = gold_sentences()
    gi = gsent.gi.to_numpy()
    # reference: the MiniLM topic-free route on the same sentences (cleaned and raw text)
    for model_name, col, tag in [(C.EMBEDDING_MODEL, "clean", "N2_gold_MiniLM_clean"), (C.EMBEDDING_MODEL, "raw", "N5_gold_MiniLM_raw"),
                                 ("sentence-transformers/all-mpnet-base-v2", "raw", "N5_gold_mpnet"),
                                 ("BAAI/bge-base-en-v1.5", "raw", "N5_gold_bge_base"),
                                 ("thenlper/gte-base", "raw", "N5_gold_gte_base")]:
        m = st_model(model_name)
        D = unit(np.stack([m.encode(ss, normalize_embeddings=True).mean(0) for ss in (def_sentences(B4_TEXT)[k] for k in DIMS)]))
        E = m.encode(gsent[col].tolist(), batch_size=256, normalize_embeddings=True)
        gold_cv(tag, E @ D.T, gi, f"Topic-free sentence vs B4 definitions with {model_name} on {col} text (gold reviews only).")
    # zero-shot NLI (local DeBERTa), one hypothesis per dimension
    from transformers import pipeline
    for nli in ("MoritzLaurer/deberta-v3-base-zeroshot-v2.0", "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"):
        clf = pipeline("zero-shot-classification", model=nli, device=0)
        res = clf(gsent.raw.tolist(), candidate_labels=[NLI_HYP[d] for d in DIMS], hypothesis_template="{}", multi_label=True, batch_size=64)
        U = np.array([[dict(zip(r["labels"], r["scores"]))[NLI_HYP[d]] for d in DIMS] for r in res])
        np.save(B8 / f"nli_gold_{nli.split('/')[-1]}.npy", U)
        gold_cv("N4_gold_" + nli.split("/")[-1].replace("-zeroshot-v2.0", ""), U, gi,
                f"Zero-shot NLI ({nli}) per sentence, one codebook hypothesis per dimension (gold reviews only).")


def supervised_variant(name, X_gold, X_all_batches, note, C_reg=1.0, balanced=False):
    """Logistic regression per dimension trained on the human gold. Gold score: 5-fold CV probabilities with a
    threshold tuned inside each training fold. Full run: fit on all gold, threshold tuned on all gold (CV probs)."""
    from sklearn.linear_model import LogisticRegression
    g = gold_table()
    gs = list(g.dims)
    rng = np.random.default_rng(RNG_SEED)
    fold = rng.permutation(len(g)) % 5
    mk = lambda: LogisticRegression(C=C_reg, max_iter=5000, class_weight="balanced" if balanced else None)
    P = np.zeros((len(g), len(DIMS)))
    for j, d in enumerate(DIMS):
        y = np.array([d in x for x in gs])
        for k in range(5):
            tr = fold != k
            P[~tr, j] = mk().fit(X_gold[tr], y[tr]).predict_proba(X_gold[~tr])[:, 1]
    pred = [set() for _ in range(len(g))]
    for k in range(5):            # threshold chosen on the training folds' CV probabilities
        tr = fold != k
        t = fit_thresholds(P[tr], [gs[i] for i in np.flatnonzero(tr)])
        for i in np.flatnonzero(~tr):
            pred[i] = {d for j, d in enumerate(DIMS) if P[i, j] >= t[j]}
    t = fit_thresholds(P, gs)
    models = [mk().fit(X_gold, np.array([d in x for x in gs])) for d in DIMS]
    rows, dims = [], []
    for start, Xb in X_all_batches():
        pb = np.column_stack([m.predict_proba(Xb)[:, 1] for m in models])
        r, c = np.nonzero(pb >= t)
        rows.append(r + start); dims.append(np.array(DIMS, dtype=object)[c])
    rd = with_stars(np.concatenate(rows), np.concatenate(dims))
    return score(rd, name, gold_pred=pred, note=note + f" Thresholds: {dict(zip(DIMS, np.round(t, 3)))}")


@section
def supervised():
    nrev = len(reviews())
    emb = np.load(C.DATA / "step1_embeddings.npy", mmap_mode="r")
    g = gold_table()
    gr = g.row.to_numpy()
    batches = lambda: ((s, np.asarray(emb[s:s + 200_000])) for s in range(0, nrev, 200_000))
    supervised_variant("N3_supervised_review", np.asarray(emb[gr]), batches,
                       "Logistic regression per dimension on the review embedding, trained on the 222 human-labelled reviews (5-fold CV, threshold tuned in-fold).")
    # stacked: per-dimension evidence from A, B and the topic-free sentence scores (15 features)
    srow, stop, SE = sentences()
    Db4 = defs("b4")[0].astype(np.float32)
    ssim = np.empty((len(srow), len(DIMS)), dtype=np.float32)
    for s in range(0, len(srow), 200_000):
        ssim[s:s + 200_000] = np.asarray(SE[s:s + 200_000], dtype=np.float32) @ Db4.T
    smax = review_max(ssim, srow, nrev)
    smax[~np.isfinite(smax)] = 0
    def onehot(rd):
        M = np.zeros((nrev, len(DIMS)), dtype=np.float32)
        M[rd.row.to_numpy(), [DIMS.index(d) for d in rd.dim]] = 1
        return M
    b = pd.read_parquet(HERE / "out/b_review_dims.parquet")
    F = np.hstack([onehot(a_rd()), onehot(b), smax])
    supervised_variant("N3b_stacked", F[gr], lambda: [(0, F)],
                       "Logistic regression per dimension on 15 features: A's labels, B's labels, and the best sentence-to-definition cosine per dimension; trained on the human gold (5-fold CV, threshold tuned in-fold).")


# ------------------------------------------------------------------ refits, with validity judged automatically
GENERIC_ANCHOR = ["great store love it", "best place ever highly recommend", "good place", "nice store", "love this place",
                  "five stars", "it was ok", "my favorite store"]


def topic_features(E_units, unit_topic, texts, stars, ids=None):
    """Per topic: generic-word share of its top words, best cosine to Teresa's and to B4's definitions, cosine to a
    generic-praise anchor, mean stars and its distance from 3."""
    from common_b import centroids, top_words
    cid, cen = centroids(E_units, unit_topic)
    words = top_words(np.asarray(texts, dtype=object), unit_topic)
    g = C.GENERIC_WORDS
    gshare = {k: float(np.mean([all(p in g for p in w.split()) for w in ws])) for k, ws in words.items()}
    Dfp, Db4 = defs("fp")[0], defs("b4")[0]
    anchor = unit(st_model().encode(GENERIC_ANCHOR, normalize_embeddings=True).mean(0, keepdims=True))[0]
    ms = pd.Series(stars).groupby(unit_topic).mean()
    F = pd.DataFrame({"generic_share": [gshare.get(int(t), 0.0) for t in cid], "max_cos_fp": (cen @ Dfp.T).max(1),
                      "max_cos_b4": (cen @ Db4.T).max(1), "cos_generic": cen @ anchor,
                      "mean_stars": ms.reindex(cid).to_numpy(), "stars_extremity": np.abs(ms.reindex(cid).to_numpy() - 3)}, index=cid)
    return F, cid, cen, words


def train_validator():
    """Learns valid/invalid from the human topic checks (A's 83 and B2's 83 topics); reports leave-one-out accuracy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    rv = pd.read_parquet(C.DATA / "step1_reviews.parquet", columns=["processed_text", "rating"])
    emb = np.load(C.DATA / "step1_embeddings.npy", mmap_mode="r")
    topic = pd.read_parquet(C.DATA / "step4_review_dims.parquet", columns=["topic"]).topic.to_numpy()
    Fa, *_ = topic_features(emb, topic, rv.processed_text.to_numpy(), rv.rating.to_numpy())
    Fa["valid"] = Fa.index.isin(valid_a()).astype(int)
    srow, stop, SE = sentences()
    import re
    from step1_embed import clean_text
    SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|(?<=[.!?])(?=[A-Z])")
    txt = pd.read_parquet(C.DATA / "step1_reviews.parquet", columns=["text"]).text.to_numpy()
    sents = [c for t in txt for c in (clean_text(p).strip() for p in SPLIT.split(str(t))) if len(c.split()) >= 2]
    Fb, *_ = topic_features(SE, stop, sents, rv.rating.to_numpy()[srow])
    Fb["valid"] = Fb.index.isin(valid_b2()).astype(int)
    F = pd.concat([Fa.assign(set="A"), Fb.assign(set="B2")])
    cols = ["generic_share", "max_cos_fp", "max_cos_b4", "cos_generic", "mean_stars", "stars_extremity"]
    X, y = F[cols].to_numpy(), F.valid.to_numpy()
    mu, sd = X.mean(0), X.std(0)
    Xs = (X - mu) / sd
    loo = np.array([LogisticRegression(C=0.5, max_iter=2000).fit(np.delete(Xs, i, 0), np.delete(y, i)).predict_proba(Xs[i:i + 1])[0, 1]
                    for i in range(len(y))])
    rule = (F.generic_share < 0.7).astype(int).to_numpy()
    R = {"topics": int(len(y)), "human_invalid": int((y == 0).sum()),
         "learned_loo_accuracy": round(float(((loo >= 0.5) == y).mean()), 3), "learned_loo_auc": round(float(roc_auc_score(y, loo)), 3),
         "learned_invalid_recall": round(float(((loo < 0.5) & (y == 0)).sum() / (y == 0).sum()), 3),
         "generic_word_rule_accuracy": round(float((rule == y).mean()), 3),
         "generic_word_rule_invalid_recall": round(float(((rule == 0) & (y == 0)).sum() / (y == 0).sum()), 3)}
    model = LogisticRegression(C=0.5, max_iter=2000).fit(Xs, y)
    (B8 / "validator.json").write_text(json.dumps(R, indent=1))
    print("validator:", R, flush=True)
    return lambda Fn: model.predict_proba((Fn[cols].to_numpy() - mu) / sd)[:, 1] >= 0.5


@section
def refits():
    import hdbscan as hdb
    import step4_match as S4
    validate = train_validator()
    rv = pd.read_parquet(C.DATA / "step1_reviews.parquet", columns=["processed_text", "rating"])
    emb = np.load(C.DATA / "step1_embeddings.npy", mmap_mode="r")
    topic, ids, cen = a_topics()
    Dfp, tfp, dfp = defs("fp")
    nrev = len(topic)
    # Topic 0 split: HDBSCAN on topic 0's own UMAP coordinates, noise sent to the nearest subtopic (as in stage 4)
    u5 = np.load(C.DATA / "step2_umap5.npy", mmap_mode="r")
    t0 = np.flatnonzero(topic == 0)
    res = {}
    for mcs in (300, 1000):
        lab = hdb.HDBSCAN(min_cluster_size=mcs, min_samples=10, core_dist_n_jobs=8).fit_predict(np.asarray(u5[t0]))
        E0 = np.asarray(emb[t0])
        from common_b import centroids
        sid, scen = centroids(E0, lab)
        lab = np.where(lab >= 0, lab, sid[(E0 @ scen.T).argmax(1)])
        F0, sid, scen, words = topic_features(E0, lab, rv.processed_text.to_numpy()[t0], rv.rating.to_numpy()[t0])
        ok = validate(F0)
        new_topic = topic.copy()
        new_topic[t0] = 1000 + lab
        allids = np.concatenate([ids[ids != 0], 1000 + sid])
        allcen = np.vstack([cen[ids != 0], scen])
        valid = (valid_a() - {0}) | {1000 + t for t, v in zip(sid, ok) if v}
        rd = topic_route(new_topic, np.arange(nrev), allids, allcen, Dfp, tfp, dfp, valid)
        tab = S4.sims_to_probs(pd.DataFrame(scen @ Dfp.T, index=sid, columns=DIMS), tfp, dfp)
        sub = [{"sub": int(t), "n": int((lab == t).sum()), "valid_auto": bool(v), "words": ", ".join(words.get(int(t), [])[:6]),
                "dims": [x for x in tab.loc[t, ["pred_dim", "pred_dim2", "pred_dim3"]] if isinstance(x, str)]} for t, v in zip(sid, ok)]
        R = score(rd, f"N6_topic0_split_mcs{mcs}", note=f"A with topic 0 re-clustered (HDBSCAN min cluster {mcs} on its UMAP coordinates) into {len(sid)} subtopics; subtopic validity by the learned validator ({sum(ok)} valid).")
        res[mcs] = sub
    (B8 / "topic0_subtopics.json").write_text(json.dumps(res, indent=1, default=str))
    # B1 topics (mood direction removed before clustering; tested in B1, never in the chain) with automatic validity
    b1 = np.load(HERE / "out/b1_labels_final.npy")
    F1, bid, bcen, _ = topic_features(emb, b1, rv.processed_text.to_numpy(), rv.rating.to_numpy())
    ok = validate(F1)
    score(topic_route(b1, np.arange(nrev), bid, bcen, Dfp, tfp, dfp, {t for t, v in zip(bid, ok) if v}), "N7_B1_topics_auto_valid",
          note=f"B1 topics (mood removed, 88 topics) with Teresa's definitions; validity by the learned validator ({int(ok.sum())} of {len(ok)} valid).")
    # how much the validator changes A itself: A's topics judged by the validator instead of the human
    Fa, aid, acen, _ = topic_features(emb, topic, rv.processed_text.to_numpy(), rv.rating.to_numpy())
    oka = validate(Fa)
    score(topic_route(topic, np.arange(nrev), aid, acen, Dfp, tfp, dfp, {t for t, v in zip(aid, oka) if v}), "N8_A_auto_valid",
          note=f"A with the learned validator instead of the human topic check ({int(oka.sum())} of {len(oka)} valid; human: {len(valid_a())}). Not a fair test (the validator was trained on these labels): shows the validator's ceiling.")


def age_years():
    d = reviews().date_relative.fillna("").str.replace("Edited ", "", regex=False)
    num = d.str.extract(r"^(a|an|\d+)\s+(day|week|month|year)")
    n = num[0].replace({"a": "1", "an": "1"}).astype(float)
    unit_ = num[1].map({"day": 1 / 365, "week": 7 / 365, "month": 1 / 12, "year": 1.0})
    return (n * unit_).to_numpy()


@section
def recency():
    """Do recent reviews deserve more weight? Predict each store's last-year mean from its older reviews."""
    age = age_years()
    b = pd.read_parquet(HERE / "out/b_review_dims.parquet").rename(columns={"text": "sig"})
    out = {}
    for name, rd in (("A_stars", a_rd()), ("B_text", b)):
        x = rd.assign(store_id=reviews().store_id.to_numpy()[rd.row.to_numpy()], age=age[rd.row.to_numpy()]).dropna(subset=["sig", "age"])
        recent, old = x[x.age < 1.5], x[x.age >= 1.5]
        tgt = recent.groupby(["store_id", "dim"]).sig.agg(["mean", "size"])
        tgt = tgt[tgt["size"] >= 5]
        res = {}
        for hl in (None, 1, 2, 3, 5, 8):
            w = np.ones(len(old)) if hl is None else 0.5 ** ((old.age.to_numpy() - 1.5) / hl)
            o = old.assign(w=w, ws=w * old.sig.to_numpy()).groupby(["store_id", "dim"]).agg(ws=("ws", "sum"), w=("w", "sum"), n=("sig", "size"))
            o = o[o.n >= 5]
            pred = (o.ws / o.w).rename("pred")
            j = tgt.join(pred, how="inner")
            per = {d: round(float(np.average((j.xs(d, level="dim")["mean"] - j.xs(d, level="dim").pred) ** 2,
                                              weights=j.xs(d, level="dim")["size"])), 5) for d in DIMS if d in j.index.get_level_values("dim")}
            res["none" if hl is None else f"half_life_{hl}y"] = {"mse_by_dim": per, "pairs": int(len(j))}
        out[name] = res
        print(name, {k: v["mse_by_dim"].get("Acceptability") for k, v in res.items()}, flush=True)
    (B8 / "recency.json").write_text(json.dumps(out, indent=1))


@section
def geography():
    """Neighbourhood measures and regression models, on Pipeline B's store scores (and A's for the stage-7 baseline)."""
    import libpysal
    from esda.moran import Moran
    from spreg import OLS, ML_Error
    from step7_tracts import nc_tracts, wls
    tr = nc_tracts().set_index("GEOID")
    tr = tr[tr["pop"] > 0]
    dt = pd.read_parquet(HERE / "out/b6_drive_times.parquet")
    dt = dt[dt.GEOID.isin(tr.index)]
    B = pd.read_csv(HERE / "out/b_store_scores.csv").set_index("store_id")
    S = pd.DataFrame({d: B[f"{d}_b_mean"] for d in DIMS})
    def wz(x):
        x = x.reindex(tr.index)
        ok = x.notna()
        m = np.average(x[ok], weights=tr["pop"][ok])
        return (x - m) / np.sqrt(np.average((x[ok] - m) ** 2, weights=tr["pop"][ok]))
    out = tr.copy()
    # supply side for 2SFCA: each store's catchment population within 16 min, Gaussian-like distance weights (E2SFCA)
    w_e2 = lambda t: np.select([t <= 5, t <= 10, t <= 16], [1.0, 0.68, 0.22], 0.0)
    d16 = dt[dt.minutes <= 16].copy()
    d16["w"] = w_e2(d16.minutes.to_numpy())
    d16["popw"] = d16.GEOID.map(tr["pop"]).to_numpy() * d16.w
    R_j = 1.0 / d16.groupby("store_id").popw.sum()
    for d in DIMS:
        q = dt.assign(s=dt.store_id.map(S[d])).dropna(subset=["s"])
        m16 = q[q.minutes <= 16].groupby("GEOID").s.mean()
        out[f"mean16_{d}"] = wz(m16.reindex(out.index))
        for tau in (4, 8):
            g = q.assign(w=np.exp(-q.minutes / tau))
            out[f"gravity{tau}_{d}"] = wz((g.w * g.s).groupby(g.GEOID).sum() / g.w.groupby(g.GEOID).sum()).reindex(out.index)
        qq = d16.assign(s=d16.store_id.map(S[d].rank(pct=True))).dropna(subset=["s"])
        qq = qq.assign(v=qq.w * qq.store_id.map(R_j) * qq.s * 1000)
        out[f"e2sfca_{d}"] = wz(qq.groupby("GEOID").v.sum().reindex(out.index).fillna(0))
    R = {"measures": {}, "spatial": {}}
    for meas in ("mean16", "gravity4", "gravity8", "e2sfca"):
        R["measures"][meas] = {}
        for d in DIMS:
            r = wls(out.reset_index(), f"{meas}_{d}")
            R["measures"][meas][d] = {"b_black": round(r["b_pct_black_c"], 3), "p": round(r["p_pct_black_c"], 4), "r2": round(r["r2"], 3), "n": r["n_tracts"]}
        R["measures"][meas]["corr_with_mean16"] = {d: round(float(out[f"{meas}_{d}"].corr(out[f"mean16_{d}"])), 3) for d in DIMS}
    # spatial dependence: OLS vs spatial-error model (unweighted; spreg's ML models take no population weights)
    for meas in ("mean16",):
        for d in DIMS:
            df = out[[f"{meas}_{d}", "pct_black", "income", "lat", "lon"]].dropna()
            df = df[df.income > 0]
            xb = df.pct_black - df.pct_black.mean(); xi = (df.income - df.income.mean()) / 10_000
            X = np.column_stack([xb, xi, xb * xi]); y = df[f"{meas}_{d}"].to_numpy()[:, None]
            pts = np.column_stack([df.lon * np.cos(np.radians(35.5)) * 69.17, df.lat * 69.17])
            W = libpysal.weights.KNN.from_array(pts, k=8); W.transform = "r"
            ols = OLS(y, X, w=W, spat_diag=True, moran=True, name_x=["black", "income", "bxi"])
            mi = Moran(ols.u.ravel(), W, permutations=199)
            err = ML_Error(y, X, w=W, name_x=["black", "income", "bxi"])
            R["spatial"][d] = {"n": int(len(df)), "ols_b_black": round(float(ols.betas[1, 0]), 3), "ols_se_black": round(float(ols.std_err[1]), 3),
                               "moran_I_residuals": round(float(mi.I), 3), "moran_p": float(mi.p_sim),
                               "sem_b_black": round(float(err.betas[1, 0]), 3), "sem_se_black": round(float(err.std_err[1]), 3),
                               "sem_lambda": round(float(err.lam), 3)}
            print("spatial", d, R["spatial"][d], flush=True)
    (B8 / "geography.json").write_text(json.dumps(R, indent=1, default=float))
    for meas, v in R["measures"].items():
        print(meas, {d: (x["b_black"], x["p"]) for d, x in v.items() if d in DIMS}, flush=True)


@section
def signals():
    """Good or bad: B7's sentiment reader against pretrained local sentiment models, on the human polarity labels.
    Each model scores every gold sentence (-1..+1); a review's signal on a dimension = mean over its sentences in that
    dimension (B's sentence labels), else the whole review; as in B7."""
    import step4_match as S4
    from transformers import pipeline
    g = gold_table()
    gsent = gold_sentences()
    srow, stop, _ = sentences()
    gidx = np.concatenate([np.flatnonzero(srow == r) for r in g.row.to_numpy()])
    assert len(gidx) == len(gsent), "gold sentences do not line up with B2"
    z = np.load(HERE / "out/b2_centroids.npz")
    Db4, tb4, db4 = defs("b4")
    tab = S4.sims_to_probs(pd.DataFrame(z["cen"].astype(np.float64) @ Db4.T, index=z["ids"], columns=DIMS), tb4, db4)
    vb = valid_b2()
    sdims = [set() if t not in vb else {x for x in tab.loc[t, ["pred_dim", "pred_dim2", "pred_dim3"]] if isinstance(x, str)} for t in stop[gidx]]
    def evaluate(sig):
        hit = tot = mid_hit = mid_tot = 0
        df = gsent.assign(sig=sig, dims=sdims)
        for gi, r in enumerate(g.itertuples()):
            sub = df[df.gi == gi]
            for d, p in r.labels.items():
                if p not in ("+", "-"):
                    continue
                inside = sub[sub.dims.map(lambda x: d in x)]
                v = (inside if len(inside) else sub).sig.mean()
                ok = np.sign(v) == (1 if p == "+" else -1)
                hit += ok; tot += 1
                if 2 <= r.rating <= 4:
                    mid_hit += ok; mid_tot += 1
        return {"pairs": tot, "correct": round(hit / tot, 3), "pairs_2to4_stars": mid_tot, "correct_2to4_stars": round(mid_hit / mid_tot, 3)}
    R = {}
    b7 = np.load(HERE / "out/b7_sentence_sentiment.npy")[gidx]
    R["B7_reader"] = evaluate(b7)
    star = reviews().star_sig.to_numpy()[g.row.to_numpy()][gsent.gi.to_numpy()]
    R["stars"] = evaluate(star)
    models = {"cardiffnlp/twitter-roberta-base-sentiment-latest": {"negative": -1, "neutral": 0, "positive": 1},
              "siebert/sentiment-roberta-large-english": {"NEGATIVE": -1, "POSITIVE": 1},
              "nlptown/bert-base-multilingual-uncased-sentiment": {"1 star": -1, "2 stars": -0.5, "3 stars": 0, "4 stars": 0.5, "5 stars": 1}}
    for name, val in models.items():
        clf = pipeline("text-classification", model=name, device=0, top_k=None, truncation=True)
        out = clf(gsent.raw.tolist(), batch_size=64)
        sig = np.array([sum(val[x["label"]] * x["score"] for x in o) for o in out])
        R[name.split("/")[-1]] = evaluate(sig)
        np.save(B8 / f"sent_gold_{name.split('/')[-1]}.npy", sig)
    (B8 / "signals.json").write_text(json.dumps(R, indent=1))
    for k, v in R.items():
        print(f"{k:45s} {v}", flush=True)


@section
def nli():
    """B9 at full scale: NLI scores for all 2.09M sentences (b9_nli_sentences.py), one threshold per dimension."""
    nrev = len(reviews())
    srow, stop, _ = sentences()
    P = np.load(HERE / "out/b9_nli_sentence_scores.npy").astype(np.float32)
    _, R = threshold_variant("N4_nli_full", review_max(P, srow, nrev),
                             "Zero-shot NLI (local DeBERTa-v3-base) on every sentence, one codebook hypothesis and one threshold per dimension (5-fold CV).")
    gate = np.isin(stop, list(valid_b2()))
    _, Rg = threshold_variant("N4_nli_full_gated", review_max(np.where(gate[:, None], P, -np.inf).astype(np.float32), srow, nrev),
                              "As N4, but sentences in humanly invalid sentence topics give nothing.")
    for nm, r in (("N4_nli_full", R), ("N4_nli_full_gated", Rg)):
        (B8 / f"{nm}_thresholds.json").write_text(json.dumps(r["thresholds"], indent=1))
    # the thresholds Pipeline B uses (b_review_dims.py): ungated or gated, following b_config.B_NLI_GATE
    import b_config as BC
    (HERE / "out/b9_nli_thresholds.json").write_text(json.dumps((Rg if BC.B_NLI_GATE else R)["thresholds"], indent=1))


@section
def uncertainty(draws=200):
    """Does store-score uncertainty matter for the tract results? Redraw every store's B score from its posterior
    (normal with the 95% interval's width), rebuild the 16-minute tract means, rerun the stage-7 WLS each time."""
    from step7_tracts import nc_tracts, wls
    tr = nc_tracts().set_index("GEOID")
    dt = pd.read_parquet(HERE / "out/b6_drive_times.parquet")
    dt = dt[(dt.minutes <= 16) & dt.GEOID.isin(tr.index)]
    B = pd.read_csv(HERE / "out/b_store_scores.csv").set_index("store_id")
    rng = np.random.default_rng(RNG_SEED)
    R = {}
    for d in DIMS:
        m, sd = B[f"{d}_b_mean"], (B[f"{d}_b_hi95"] - B[f"{d}_b_lo95"]) / 3.92
        ok = m.notna()
        m, sd = m[ok], sd[ok]
        q = dt[dt.store_id.isin(m.index)]
        def coef(scores):
            E = q.assign(s=q.store_id.map(scores)).groupby("GEOID").s.mean().reindex(tr.index)
            ok2 = E.notna()
            mu = np.average(E[ok2], weights=tr["pop"][ok2]); s_ = np.sqrt(np.average((E[ok2] - mu) ** 2, weights=tr["pop"][ok2]))
            t = tr.assign(y=(E - mu) / s_).reset_index()
            return wls(t, "y")
        base = coef(m)
        bs = [coef(pd.Series(rng.normal(m, sd), index=m.index))["b_pct_black_c"] for _ in range(draws)]
        from scipy.stats import norm
        tstat = norm.isf(max(base["p_pct_black_c"], 1e-300) / 2)
        R[d] = {"b_black": round(base["b_pct_black_c"], 3), "wls_se": round(float(abs(base["b_pct_black_c"]) / tstat), 3),
                "p": base["p_pct_black_c"], "draws_mean": round(float(np.mean(bs)), 3), "draws_sd": round(float(np.std(bs)), 3),
                "draws_ci95": [round(float(np.quantile(bs, .025)), 3), round(float(np.quantile(bs, .975)), 3)]}
        print("uncertainty", d, R[d], flush=True)
    (B8 / "uncertainty.json").write_text(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    for s in sys.argv[1:] or SECTIONS:
        SECTIONS[s]()
