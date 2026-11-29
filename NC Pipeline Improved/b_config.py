"""Pipeline B's switches (2026-11-28). Each can be overridden with an environment variable of the same name, so any
earlier version can be rerun, e.g.  B_LABELS=topics B_SENTIMENT=b7 B_RECENCY_HALF_LIFE=0 b_pipeline.py  is B v1.

B_LABELS             which dimension(s) a sentence is about
                       "topics": B2 sentence topics + B4 codebook definitions (B v1)
                       "nli":    B9 zero-shot NLI per sentence (local DeBERTa), one codebook hypothesis per dimension,
                                 thresholds tuned on the human gold (out/b9_nli_thresholds.json)
B_NLI_GATE           with "nli": sentences in humanly invalid sentence topics give no dimension (1) or still count (0)
B_SENTIMENT          good or bad: "b7" (B7's reader trained on stars) or "roberta" (B10, pretrained local model)
B_RECENCY_HALF_LIFE  years; a review's weight in its store's score halves every this many years (0 = off).
                     Accessibility is exempt: location and parking don't change, and weighting made it worse (b8 recency).
"""
import os

B_LABELS = os.environ.get("B_LABELS", "nli")
B_NLI_GATE = os.environ.get("B_NLI_GATE", "0") == "1"
B_SENTIMENT = os.environ.get("B_SENTIMENT", "roberta")
B_RECENCY_HALF_LIFE = float(os.environ.get("B_RECENCY_HALF_LIFE", "3"))
B_RECENCY_EXEMPT = ("Accessibility",)


def describe() -> dict:
    return {"labels": B_LABELS, "nli_gate": B_NLI_GATE if B_LABELS == "nli" else None, "sentiment": B_SENTIMENT,
            "recency_half_life_years": B_RECENCY_HALF_LIFE or None, "recency_exempt": list(B_RECENCY_EXEMPT)}
