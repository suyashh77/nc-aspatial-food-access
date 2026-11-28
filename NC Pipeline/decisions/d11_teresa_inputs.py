"""D11. Does Pipeline A's stage 6 code reproduce Teresa's store scores from her own inputs?

Runs step6_store_scores.aggregate() and pool_one() on her Raleigh reviews with her own topic labels and validity
(Teresa Project/Raleigh_Data/raleigh_ring_reviews_with_dims.csv: rows whose pred_dim is a dimension; "invalid topic"
and "outlier" are dropped, as her notebook 6 keeps only manually valid topics) and compares with her saved
store_scores.csv: counts, raw means and SEs exactly; pooled means up to Monte Carlo noise (she sampled with PyMC's
default NUTS, we with nutpie, same model and seed); and her z columns (z of raw means and of pooled means, population SD).
Output: decisions/out/d11_teresa_inputs.json
"""
import json

from common import *
from step6_store_scores import aggregate, pool_one

R = {}
r = pd.read_csv(C.ROOT / "Teresa Project/Raleigh_Data/raleigh_ring_reviews_with_dims.csv", low_memory=False)
her = pd.read_csv(C.ROOT / "Teresa Project/Raleigh_Data/store_scores.csv").set_index("placeId")
valid = r[r.pred_dim.isin(DIMS)].rename(columns={"reviewId": "id", "placeId": "store_id", "stars": "rating"})
R["inputs"] = {"reviews": int(len(r)), "reviews_in_valid_topics": int(len(valid)), "stores": int(r.placeId.nunique()),
               "her_stores": int(len(her))}
_, s = aggregate(valid)
R["raw"], R["pooled"], R["z"] = {}, {}, {}
for d in DIMS:
    sd = s[s.dim == d].set_index("store_id")
    j = her[[f"{d}_mean", f"{d}_n", f"{d}_se"]].join(sd[["raw_mean_signal", "n_reviews", "raw_se_signal"]], how="outer")
    same_n = j[f"{d}_n"].fillna(0).eq(j.n_reviews.fillna(0))
    R["raw"][d] = {"stores": int(len(sd)), "stores_with_same_n": int(same_n.sum()),
                   "max_abs_diff_mean_where_same_n": float((j[f"{d}_mean"] - j.raw_mean_signal)[same_n].abs().max()),
                   "max_abs_diff_se_where_same_n": float((j[f"{d}_se"] - j.raw_se_signal)[same_n].abs().max()),
                   "her_extra_label_rows": int((j[f"{d}_n"].fillna(0) - j.n_reviews.fillna(0)).sum())}
    df = sd[sd.n_reviews > 0].dropna(subset=["raw_mean_signal", "raw_se_signal"])
    th = pool_one(df, d).posterior["theta"].stack(sample=("chain", "draw")).values
    pm_ = pd.Series(th.mean(1), index=df.index)
    k = pd.concat([her[f"{d}_pooled_mean"], pm_], axis=1, keys=["her", "ours"]).dropna()
    R["pooled"][d] = {"stores": int(len(k)), "max_abs_diff": round(float((k.her - k.ours).abs().max()), 4),
                      "mean_abs_diff": round(float((k.her - k.ours).abs().mean()), 4),
                      "spearman": round(float(k.her.corr(k.ours, method="spearman")), 4),
                      "her_median_ci_width": round(float(her[f"{d}_ci_width"].median()), 3)}
    m, p = her[f"{d}_mean"], her[f"{d}_pooled_mean"]
    R["z"][d] = {f"{c}_ddof{dd}": float((((x - x.mean()) / x.std(ddof=dd)) - her[col]).abs().max())
                 for c, x, col in (("raw_z", m, f"{d}_z"), ("pooled_z", p, f"{d}_pooled_z")) for dd in (0, 1)}
    print(d, R["raw"][d], R["pooled"][d], flush=True)
(OUT / "d11_teresa_inputs.json").write_text(json.dumps(R, indent=1, default=float))
