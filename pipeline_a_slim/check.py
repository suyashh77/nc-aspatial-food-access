"""Recompute each step from the shipped inputs and compare with the shipped outputs.  python check.py

Embedding is checked on a 2,000-review sample (only if sentence-transformers is installed): the full run needs a GPU.
"""
import numpy as np
import pandas as pd

import pipeline_a as A


def check_clean() -> None:
    new = A.load_reviews()
    old = pd.read_parquet(A.S1 / "reviews.parquet", columns=["id", "processed_text"])
    assert new.id.equals(old.id) and new.processed_text.equals(old.processed_text)
    print(f"step 1 cleaning: {len(new):,} reviews, identical")


def check_labels() -> None:
    td = pd.read_csv(A.S3 / "topic_dims.csv")
    new = A.label_topics(td[A.DIMS].to_numpy())
    for c in A.LABELS:
        assert new[c].fillna("").equals(td[c].fillna("")), c
    print(f"step 3 labels: {len(td)} topics, identical")


def check_sample_embedding(n: int = 2000) -> None:
    try:
        from safetensors.numpy import load_file
        enc = A.encoder()
    except ImportError:
        print("step 1 embedding + step 3 topic assignment: skipped (pip install sentence-transformers safetensors)")
        return
    rv = pd.read_parquet(A.S1 / "reviews.parquet", columns=["id", "processed_text"]).sample(n, random_state=0)
    te = load_file(str(A.S2 / "topic_model/topic_embeddings.safetensors"))["topic_embeddings"]
    te /= np.linalg.norm(te, axis=1, keepdims=True)
    topic = (enc.encode(rv.processed_text.tolist(), normalize_embeddings=True) @ te.T).argmax(1) - 1
    old = pd.read_parquet(A.S3 / "review_dims.parquet", columns=["id", "topic"]).set_index("id").topic.loc[rv.id]
    share = (topic == old.to_numpy()).mean()
    assert share > 0.99, share     # CPU vs GPU float noise can flip a near-tie
    print(f"step 1 embedding + step 3 topic assignment: {share:.1%} of {n:,} sampled reviews agree")


def check_scores() -> None:
    new = A.raw_scores(pd.read_parquet(A.S3 / "review_dims.parquet"),
                       pd.read_parquet(A.S1 / "reviews.parquet", columns=["id", "rating"]),
                       pd.read_csv(A.S4 / "topic_check.csv"), pd.read_csv(A.S5 / "stores.csv"))
    old = pd.read_csv(A.S5 / "store_raw_dimension_scores.csv")
    pd.testing.assert_frame_equal(new, old, check_dtype=False, atol=1e-9)
    print(f"step 5 raw scores: {len(new):,} stores, identical")


if __name__ == "__main__":
    check_clean()
    check_labels()
    check_scores()
    check_sample_embedding()
