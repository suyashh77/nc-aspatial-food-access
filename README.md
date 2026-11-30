# NC aspatial food access: Phase 2 code

Teresa Groton's review-scoring method at NC scale (Pipeline A), the tested improvements (Pipeline B), and the decision tests behind every method choice. Input: the Phase 1 frozen review database (4,442 stores, 1,941,538 reviews). Final output: a raw score per store and dimension (n, mean, se), with no pooling and no z-scores.

| Path | What |
|---|---|
| `pipeline_a_slim/` | **The final pipeline.** Pipeline A in one script (`embed`, `dims`, `scores`) plus `check.py`, which recomputes and compares. It expects the project folder's `2_Store_Scores/` layout: copy both files to `2_Store_Scores/Code/` and run from there |
| `NC Pipeline/` | Pipeline A as research scripts (`step1`–`step7`), decision tests D1–D12 (`decisions/`), the labeling pages (`apps/`), tests |
| `NC Pipeline Improved/` | Pipeline B: sentence-level NLI labels, RoBERTa sentiment, recency weights, pooling, drive-time markets. Reads A's outputs, never writes them |
| `PIPELINE_GUIDE.md` | The full method, every decision test and every number, with a changelog |
| `run_after_labeling.sh` | Reruns both pipelines from the human labels |
| `place_data.sh`, `build_drive_package.py` | Move data into a fresh clone; build the export folder (also holds the raw-score function the tests use) |
| `requirements.txt` | Exact package versions from the lab VM. Steps 1–3 also need RAPIDS cuML and a CUDA GPU |

Outputs, databases and embeddings are not in git (the `.gitignore` is an allowlist). Licensed foot-traffic and places data (Advan, SafeGraph) never goes in this repo.

Tests: `cd "NC Pipeline" && python -m pytest -q tests`.

The scraper and store-universe code is at `github.com/suyashh77/gmaps-scraper`. This repo holds code only: no reviews, results or licensed data.
