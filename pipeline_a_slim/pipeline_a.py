"""Pipeline A: Teresa Groton's review method at NC scale, up to raw store scores.

    python pipeline_a.py embed    # step 1: clean + embed every review with text (GPU ~2 min, CPU ~1 h)
    python pipeline_a.py dims     # step 3: nearest saved topic, then topic -> the five A's
    python pipeline_a.py scores   # step 5: valid topics x star signal -> raw score per store x dimension

Step 2 (UMAP + HDBSCAN + BERTopic) ran once on a GPU; the model is frozen in Step2_Topics/topic_model/.
Refitting would renumber every topic and void the human topic check (step 4). The fit code is in the
GitHub repo (NC Pipeline/step2_umap.py, step3_topics.py). Stops before pooling and z-scores on purpose.
Needs: numpy, pandas, pyarrow; embed/dims also need sentence-transformers and safetensors.
"""
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
J = ROOT / "Step_Data"
S1, S2, S3, S4, S5 = (J / s for s in ("Step1_Clean_and_Embed", "Step2_Topics", "Step3_Match_to_Dimensions",
                                       "Step4_Human_Topic_Check", "Step5_Raw_Store_Scores"))
DB = ROOT.parent / "1_Dataset/Final_Data/Step_5_master_reviews_FROZEN_2026-10-24.db"
MODEL = "sentence-transformers/all-MiniLM-L12-v2"
DIMS = ["Availability", "Accessibility", "Accommodation", "Affordability", "Acceptability"]
LABELS = ["pred_dim", "pred_dim2", "pred_dim3"]
TAU, DELTA = 0.11, 0.17                  # Teresa's softmax temperature and multi-label margin
SIGNAL = {1: -1, 2: 0, 3: 0, 4: 0, 5: 1}  # stars -> signal

# Teresa's strip list (Raleigh chain names), verbatim, plus 14 tokens of NC chains with >5 stores (our one change).
STOPWORDS = ['publix', 'harris', 'teeter', 'ht', 'teeters', 'Publix', 'Harris', 'Teeter', 'HT', 'lion', 'Lion', 'lions',
             'aldi', 'Aldi', 'aldis', 'lidl', 'Lidl', 'Carlie', 'carlie', 'wegmans', 'Wegmans', 'sprouts', 'lowes', 'Lowes',
             'trader', 'Trader', 'joes', 'Joes', 'walmart', 'Walmart', 'kroger', "Kroger", 'Aldis', 'piggly', 'Piggly',
             'piggly wiggly', 'Piggly Wiggly', 'pigglywiggly', 'PigglyWiggly', 'wiggly', 'piggy',
             'ingles', 'iga', 'gnc', 'costco', 'costcos', 'sams', 'dg', 'carlies', 'shoppe', 'walmarts', 'krogers',
             'publixs', 'lidls', 'wegman']

# Thesis slide 71, first-person text: the only version that reproduces her saved Raleigh numbers (decision test D1).
DEFINITIONS = {
    "Availability": "There is a grocery store in my neighborhood, and it has plenty of food for the people who live nearby. "
    "The store is big enough that all the people who live here can easily get food here. The store has all the food that I need. "
    "The shelves are well stocked and there are usually not empty shelves. When I need basic items, this store has them available.",
    "Accessibility": "I can physically get to this store easily. It is close to my house, and it is not difficult to drive there. "
    "I can also take the bus, bike, or walk to my destination. The parking lot is really convenient and I never have a hard time "
    "getting to this grocery store. The layout of this store is really organized.",
    "Accommodation": "This store is open at the hours I need, but sometimes it closes early. It has a lot of payment options and "
    "takes apple pay, SNAP, WIC, and other payment options without any issues. There are gluten free and sugar free options to "
    "accommodate my needs.",
    "Affordability": "The prices at this store are great. Everything in the store is worth the cost. Some things are overpriced "
    "but I can use my savings card and get good deals on products. They have sales and discounts that make the prices more affordable.",
    "Acceptability": "People judge this store by its friendly employees, fresh, high quality food, and clean bathrooms. Rude customer "
    "service and dirty stores are unacceptable. The food here is always fresh and high quality, especially the produce. There is a "
    "great selection and variety of my favorite foods.",
}


def clean_text(text):
    """Teresa notebook 2 cell 6: lowercase, drop html tags, punctuation and store names."""
    text = re.sub(r'[^\w\s]', '', re.sub(r'<.*?>', '', text.lower()))
    return ' '.join(w for w in text.split() if w not in STOPWORDS)


def load_reviews() -> pd.DataFrame:
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as con:
        df = pd.read_sql("SELECT id, store_id, rating, review_text AS text FROM reviews "
                         "WHERE review_text IS NOT NULL AND trim(review_text) <> '' ORDER BY id", con)
    df["processed_text"] = df.text.map(clean_text)
    return df[df.processed_text.str.strip() != ""].reset_index(drop=True)   # cleaned to nothing: dropped, as she did


def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL)


def embed() -> None:
    df = load_reviews()
    df.to_parquet(S1 / "reviews.parquet", index=False)
    # ponytail: whole matrix in RAM (1.5 GB); write in chunks to a memmap if the machine is short of memory
    emb = encoder().encode(df.processed_text.tolist(), batch_size=512, normalize_embeddings=True, show_progress_bar=True)
    np.save(S1 / "embeddings.npy", emb.astype(np.float32))


def label_topics(sims: np.ndarray) -> pd.DataFrame:
    """Teresa notebook 3 cell 24: softmax of centred cosines; 2nd/3rd label when within DELTA of the top."""
    x = sims - sims.mean(1, keepdims=True)
    p = np.exp((x - x.max(1, keepdims=True)) / TAU)
    p /= p.sum(1, keepdims=True)
    order = np.argsort(-p, 1)
    top = np.take_along_axis(p, order, 1)
    out = pd.DataFrame(sims, columns=DIMS).join(pd.DataFrame(p, columns=[f"{d}_p" for d in DIMS]))
    for k, col in enumerate(LABELS):
        out[col] = np.where(top[:, 0] - top[:, k] <= DELTA, np.array(DIMS)[order[:, k]], None)
    return out


def dims() -> None:
    from safetensors.numpy import load_file
    emb = np.load(S1 / "embeddings.npy")
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    te = load_file(str(S2 / "topic_model/topic_embeddings.safetensors"))["topic_embeddings"]
    te /= np.linalg.norm(te, axis=1, keepdims=True)
    topic = (emb @ te.T).argmax(1) - 1          # row 0 is the outlier topic -1 (BERTopic's transform)
    keep = topic >= 0
    ids, inv = np.unique(topic[keep], return_inverse=True)
    cen = np.zeros((len(ids), emb.shape[1]))
    np.add.at(cen, inv, emb[keep])               # sum then renormalise = her mean-then-normalise centroid
    cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    defs = encoder().encode([DEFINITIONS[d] for d in DIMS], normalize_embeddings=True)
    td = label_topics(cen @ defs.T.astype(np.float64))
    td.insert(0, "n_reviews", np.bincount(inv))
    td.insert(0, "Topic", ids)
    td.to_csv(S3 / "topic_dims.csv", index=False)
    rv = pd.read_parquet(S1 / "reviews.parquet", columns=["id", "store_id"]).assign(topic=topic)
    rv.merge(td[["Topic", *LABELS]], how="left", left_on="topic", right_on="Topic").drop(columns="Topic") \
      .to_parquet(S3 / "review_dims.parquet", index=False)


def raw_scores(review_dims: pd.DataFrame, ratings: pd.DataFrame, check: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Per store x dimension: n reviews, mean signal (-1..+1), SE = population SD / sqrt(n) (blank when n < 2).
    A review counts toward every label of its topic, only if people judged the topic valid. Reviews with no stars
    carry no signal and are left out."""
    valid = set(check.Topic[check.manual_topic_status == "valid"])
    rd = review_dims[review_dims.topic.isin(valid)].merge(ratings, on="id")
    rd["signal"] = rd.rating.map(SIGNAL)
    long = rd.dropna(subset=["signal"]).melt(id_vars=["store_id", "signal"], value_vars=LABELS, value_name="dim").dropna()
    g = long.groupby(["store_id", "dim"]).signal
    s = pd.DataFrame({"n": g.size(), "mean": g.mean(), "se": g.std(ddof=0) / np.sqrt(g.size())})
    s.loc[s.n < 2, "se"] = np.nan
    wide = s.unstack("dim").swaplevel(axis=1)
    wide = wide[[(d, m) for d in DIMS for m in ("n", "mean", "se")]]
    wide.columns = [f"{d}_{m}" for d, m in wide.columns]
    out = stores.merge(wide, how="left", left_on="store_id", right_index=True)
    ncols = [f"{d}_n" for d in DIMS]
    out[ncols] = out[ncols].fillna(0).astype(int)
    return out


def scores() -> None:
    raw_scores(pd.read_parquet(S3 / "review_dims.parquet"),
               pd.read_parquet(S1 / "reviews.parquet", columns=["id", "rating"]),
               pd.read_csv(S4 / "topic_check.csv"), pd.read_csv(S5 / "stores.csv")
               ).to_csv(S5 / "store_raw_dimension_scores.csv", index=False)


if __name__ == "__main__":
    steps = {"embed": embed, "dims": dims, "scores": scores}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]]()
