"""B8: one yardstick for every variant (Pipeline A, each B switch, and the new ideas).

A variant is a long table `rd` with one row per (review row, dimension) that the variant says the review counts
toward, and a `sig` column (the review's signal on that dimension, -1..+1: star signal or text sentiment).
`row` is the position in NC Pipeline/data/step1_reviews.parquet.

score(rd, name) returns:
  gold         precision / recall / F1 per dimension and micro-F1 against the human answer key (decisions/common.gold:
               majority of 3+ raters, all 242 reviews; the 20 with no access content count against false positives), with a 95% bootstrap interval for micro-F1 and a
               paired bootstrap of the difference from Pipeline A (share of resamples where the variant is better).
               Variants fitted on the gold set must pass `gold_pred` (cross-validated predictions) instead.
  polarity     share of the gold "+"/"-" dimension labels whose sign the variant's signal gets right, among the pairs
               where the variant gives the review that dimension (and overall, counting a missing label as wrong).
  coverage     share of reviews counting toward each dimension.
  reliability  split-half reliability of store raw means (stores with >= 10 reviews on the dimension): reviews of
               each store split at random into halves, Pearson r between halves across stores, Spearman-Brown
               corrected; mean of 5 splits. High = a store's score is measured consistently.
  distinct     mean correlation between the five dimension scores across stores (>= 20 reviews on both). Lower =
               the dimensions carry more separate information. Read with reliability: tagging every review with
               every dimension is perfectly reliable and not distinct at all.
  vs_A         Spearman rank agreement of store raw means with Pipeline A (stores with >= 20 reviews in both).
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A_DIR = HERE.parent / "NC Pipeline"
sys.path[:0] = [str(A_DIR), str(A_DIR / "decisions"), str(HERE)]
import config as C  # noqa: E402
from definitions import DIMS  # noqa: E402

B8 = HERE / "out" / "b8"
B8.mkdir(parents=True, exist_ok=True)
RNG_SEED = 8


@lru_cache(1)
def reviews() -> pd.DataFrame:
    rv = pd.read_parquet(C.DATA / "step1_reviews.parquet", columns=["id", "store_id", "rating", "date_relative"])
    rv["star_sig"] = rv.rating.map(C.SIGNAL).astype(float)
    return rv


@lru_cache(1)
def gold_table() -> pd.DataFrame:
    from common import gold
    g = gold("human").copy()        # all 242 consensus reviews, including the ones raters agreed have no access content
    pos = pd.Series(np.arange(len(reviews())), index=reviews().id)
    g["row"] = pos.reindex(g.id).to_numpy()
    return g.reset_index(drop=True)


def with_stars(rows: np.ndarray, dims: np.ndarray) -> pd.DataFrame:
    rd = pd.DataFrame({"row": rows, "dim": dims})
    rd["sig"] = reviews().star_sig.to_numpy()[rd.row.to_numpy()]
    return rd


def a_rd(validity: str = "human") -> pd.DataFrame:
    """Pipeline A's review labels (stage 4 topic route, first-person definitions)."""
    r = pd.read_parquet(C.DATA / "step4_review_dims.parquet", columns=["topic", "pred_dim", "pred_dim2", "pred_dim3"])
    if validity == "human":
        m = pd.read_csv(C.DATA / "step5_manual_scores.csv")
        valid = set(m.Topic[m.manual_topic_status == "valid"])
    else:
        p = pd.read_csv(C.DATA / "parents_draft.csv")
        valid = set(p.topic[~p.parent.str.startswith(("General praise", "No clear subject"))])
    ok = r.topic.isin(valid).to_numpy()
    parts = []
    for c in ("pred_dim", "pred_dim2", "pred_dim3"):
        sel = ok & r[c].isin(DIMS).to_numpy()
        parts.append(pd.DataFrame({"row": np.flatnonzero(sel), "dim": r[c].to_numpy()[sel]}))
    rd = pd.concat(parts).drop_duplicates()
    return with_stars(rd.row.to_numpy(), rd.dim.to_numpy())


def sets_for(rd: pd.DataFrame, rows) -> list[set]:
    sub = rd[rd.row.isin(set(rows))]
    m = sub.groupby("row").dim.agg(set)
    return [m.get(r, set()) for r in rows]


def _prf(pred: list[set], gold: list[set]) -> dict:
    out = {}
    for d in DIMS:
        tp = sum(d in p and d in g for p, g in zip(pred, gold))
        npd, ng = sum(d in p for p in pred), sum(d in g for g in gold)
        pr, rc = (tp / npd if npd else 0.0), (tp / ng if ng else 0.0)
        out[d] = {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0}
    tp = sum(len(p & g) for p, g in zip(pred, gold))
    npd, ng = sum(map(len, pred)), sum(map(len, gold))
    pr, rc = (tp / npd if npd else 0.0), tp / ng
    out["micro"] = {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0}
    return out


def _micro_f1(pred, gold, idx) -> float:
    tp = sum(len(pred[i] & gold[i]) for i in idx)
    npd = sum(len(pred[i]) for i in idx)
    ng = sum(len(gold[i]) for i in idx)
    pr, rc = (tp / npd if npd else 0.0), tp / ng
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


@lru_cache(1)
def _a_gold_pred() -> tuple:
    g = gold_table()
    return tuple(sets_for(a_rd(), g.row.tolist()))


def gold_scores(pred: list[set], n_boot: int = 2000) -> dict:
    g = gold_table()
    gold = list(g.dims)
    res = _prf(pred, gold)
    rng = np.random.default_rng(RNG_SEED)
    a = list(_a_gold_pred())
    n = len(gold)
    boots, diffs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        f = _micro_f1(pred, gold, idx)
        boots.append(f)
        diffs.append(f - _micro_f1(a, gold, idx))
    res["micro"]["f1_ci95"] = [round(float(np.quantile(boots, .025)), 3), round(float(np.quantile(boots, .975)), 3)]
    res["micro"]["diff_vs_A"] = round(float(np.mean(diffs)), 4)
    res["micro"]["diff_vs_A_ci95"] = [round(float(np.quantile(diffs, .025)), 3), round(float(np.quantile(diffs, .975)), 3)]
    res["micro"]["p_better_than_A"] = round(float(np.mean(np.array(diffs) > 0)), 3)
    res["reviews"] = n
    # the random part of the gold sample only (the rest was chosen by keyword for the small dimensions, which
    # inflates how often they occur): the fairest estimate of accuracy on reviews in general
    rnd = np.flatnonzero((g.src == "random").to_numpy())
    rb, rd_ = [], []
    for _ in range(n_boot):
        idx = rnd[rng.integers(0, len(rnd), len(rnd))]
        f = _micro_f1(pred, gold, idx)
        rb.append(f)
        rd_.append(f - _micro_f1(a, gold, idx))
    res["random_only"] = {"reviews": int(len(rnd)), "micro": _prf([pred[i] for i in rnd], [gold[i] for i in rnd])["micro"],
                          "f1_ci95": [round(float(np.quantile(rb, .025)), 3), round(float(np.quantile(rb, .975)), 3)],
                          "diff_vs_A": round(float(np.mean(rd_)), 4),
                          "diff_vs_A_ci95": [round(float(np.quantile(rd_, .025)), 3), round(float(np.quantile(rd_, .975)), 3)]}
    res["random_only"].update({d: v for d, v in _prf([pred[i] for i in rnd], [gold[i] for i in rnd]).items() if d != "micro"})
    return res


def polarity(rd: pd.DataFrame) -> dict:
    g = gold_table()
    key = rd.set_index(["row", "dim"]).sig
    key = key[~key.index.duplicated()]
    rows = [(r.row, d, p, r.rating) for r in g.itertuples() for d, p in r.labels.items() if p in ("+", "-")]
    hit, tot, cov = 0, 0, 0
    mid_hit, mid_tot = 0, 0
    for row, d, p, stars in rows:
        y = 1 if p == "+" else -1
        s = key.get((row, d))
        tot += 1
        if s is not None and np.isfinite(s):
            cov += 1
            ok = np.sign(s) == y
            hit += ok
            if 2 <= stars <= 4:
                mid_tot += 1
                mid_hit += ok
    return {"pairs": tot, "with_label": cov, "correct_given_label": round(hit / cov, 3) if cov else None,
            "correct_overall": round(hit / tot, 3), "correct_given_label_2to4_stars": round(mid_hit / mid_tot, 3) if mid_tot else None}


def store_frame(rd: pd.DataFrame) -> pd.DataFrame:
    x = rd.assign(store_id=reviews().store_id.to_numpy()[rd.row.to_numpy()]).dropna(subset=["sig"])
    return x


def reliability(rd: pd.DataFrame, min_n: int = 10, splits: int = 5) -> dict:
    x = store_frame(rd)
    out = {}
    rng = np.random.default_rng(RNG_SEED)
    for d in DIMS:
        xd = x[x.dim == d]
        n = xd.groupby("store_id").size()
        xd = xd[xd.store_id.isin(n.index[n >= min_n])]
        if xd.store_id.nunique() < 30:
            out[d] = None
            continue
        rs = []
        for _ in range(splits):
            half = rng.random(len(xd)) < 0.5
            m = xd.assign(h=half).groupby(["store_id", "h"]).sig.mean().unstack().dropna()
            r = m[True].corr(m[False])
            rs.append(2 * r / (1 + r))
        out[d] = {"stores": int(xd.store_id.nunique()), "split_half": round(float(np.mean(rs)), 3)}
    return out


def store_means(rd: pd.DataFrame, min_n: int = 20) -> pd.DataFrame:
    x = store_frame(rd)
    g = x.groupby(["store_id", "dim"]).sig.agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= min_n]
    return g.pivot(index="store_id", columns="dim", values="mean")


def distinct(rd: pd.DataFrame) -> float:
    S = store_means(rd)
    c = S.corr(min_periods=100).to_numpy()
    iu = np.triu_indices_from(c, 1)
    return round(float(np.nanmean(c[iu])), 3)


@lru_cache(1)
def _a_store_means() -> pd.DataFrame:
    return store_means(a_rd())


def vs_a(rd: pd.DataFrame) -> dict:
    S, A = store_means(rd), _a_store_means()
    out = {}
    for d in DIMS:
        if d in S and d in A:
            j = pd.concat([S[d], A[d]], axis=1, keys=["v", "a"]).dropna()
            out[d] = round(float(j.v.corr(j.a, method="spearman")), 3) if len(j) > 30 else None
    return out


def coverage(rd: pd.DataFrame) -> dict:
    n = len(reviews())
    out = {"any": round(rd.row.nunique() / n, 3)}
    out.update({d: round(rd[rd.dim == d].row.nunique() / n, 3) for d in DIMS})
    g = gold_table()
    rnd = g[g.src == "random"]
    out["human_share_random_gold"] = {"any": round(float((rnd.dims.map(len) > 0).mean()), 3),
                                      **{d: round(float(rnd.dims.map(lambda x: d in x).mean()), 3) for d in DIMS}}
    return out


def score(rd: pd.DataFrame, name: str, gold_pred: list[set] | None = None, note: str = "") -> dict:
    """Score a variant and save out/b8/<name>.json. gold_pred: cross-validated gold predictions for fitted variants."""
    g = gold_table()
    pred = gold_pred if gold_pred is not None else sets_for(rd, g.row.tolist())
    R = {"name": name, "note": note, "gold": gold_scores(pred), "polarity": polarity(rd), "coverage": coverage(rd),
         "reliability": reliability(rd), "distinct": distinct(rd), "vs_A": vs_a(rd),
         "gold_pred": [sorted(x) for x in pred]}
    (B8 / f"{name}.json").write_text(json.dumps(R, indent=1, default=float))
    m = R["gold"]["micro"]
    ro = R["gold"]["random_only"]
    print(f"{name:34s} F1 {m['f1']:.3f} {m['f1_ci95']}  vs A {m['diff_vs_A']:+.3f} (p_better {m['p_better_than_A']})  "
          f"random-only F1 {ro['micro']['f1']:.3f} vs A {ro['diff_vs_A']:+.3f} {ro['diff_vs_A_ci95']}  "
          f"cov {R['coverage']['any']:.2f}  pol {R['polarity']['correct_given_label']}  distinct {R['distinct']}", flush=True)
    return R


def paired(name_x: str, name_y: str, n_boot: int = 4000) -> dict:
    """Paired bootstrap of micro-F1(x) - micro-F1(y) on the same gold reviews (all, and the random part only)."""
    g = gold_table()
    gold = list(g.dims)
    px = [set(v) for v in json.loads((B8 / f"{name_x}.json").read_text())["gold_pred"]]
    py = [set(v) for v in json.loads((B8 / f"{name_y}.json").read_text())["gold_pred"]]
    rng = np.random.default_rng(RNG_SEED)
    out = {}
    for part, pool in (("all", np.arange(len(g))), ("random", np.flatnonzero((g.src == "random").to_numpy()))):
        ds = []
        for _ in range(n_boot):
            idx = pool[rng.integers(0, len(pool), len(pool))]
            ds.append(_micro_f1(px, gold, idx) - _micro_f1(py, gold, idx))
        out[part] = {"diff": round(float(_micro_f1(px, gold, pool) - _micro_f1(py, gold, pool)), 4),
                     "ci95": [round(float(np.quantile(ds, .025)), 3), round(float(np.quantile(ds, .975)), 3)],
                     "p_x_better": round(float(np.mean(np.array(ds) > 0)), 3)}
    return out
